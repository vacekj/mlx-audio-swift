//
//  HiggsAudioSampler.swift
//  MLXAudio
//
//  Delay-pattern utilities and the SGLang-compatible delayed multi-codebook
//  sampler for Higgs Audio v3. Ported from
//  mlx_audio/tts/models/higgs_audio_v3/generation.py.
//

import Foundation
@preconcurrency import MLX

let higgsStopCode: Int32 = -1

/// Mutable state for the delayed multi-codebook sampler.
struct HiggsSamplerState {
    let numCodebooks: Int
    var delayCount: Int = 0
    var eocCountdown: Int? = nil
    var generationDone: Bool = false
    var lastCodes: MLXArray? = nil

    init(numCodebooks: Int) { self.numCodebooks = numCodebooks }
}

/// Convert delayed rows ``[L, N]`` back to raw codec codes ``[L - N + 1, N]``
/// by gathering the delay-pattern diagonal.
func higgsReverseDelayPattern(_ delayed: MLXArray) -> MLXArray {
    let length = delayed.dim(0)
    let numCodebooks = delayed.dim(1)
    let t = length - numCodebooks + 1
    precondition(t > 0, "delayed rows have L=\(length), N=\(numCodebooks); need L >= N")
    var cols: [MLXArray] = []
    for c in 0..<numCodebooks {
        let col = delayed[c..<(c + t), c..<(c + 1)]
        cols.append(col)
    }
    return MLX.concatenated(cols, axis: 1)
}

/// Forward delay pattern: raw codec codes ``[T, N]`` -> delayed rows
/// ``[T + N - 1, N]``. Codebook ``c`` is shifted down by ``c`` rows: the head is
/// filled with the BOC token (``c`` rows), the raw codes occupy rows
/// ``[c, c+T)``, and the tail is filled with the EOC token. This is the layout
/// the reference-audio codes must take before being embedded into the prompt.
func higgsApplyDelayPattern(_ codes: MLXArray, bocId: Int, eocId: Int) -> MLXArray {
    let t = codes.dim(0)
    let n = codes.dim(1)
    let length = t + n - 1
    var cols: [MLXArray] = []
    for c in 0..<n {
        let raw = codes[0..<t, c..<(c + 1)] // [T, 1]
        var pieces: [MLXArray] = []
        if c > 0 {
            pieces.append(MLXArray.full([c, 1], values: MLXArray(Int32(bocId))))
        }
        pieces.append(raw)
        let tail = length - (c + t)
        if tail > 0 {
            pieces.append(MLXArray.full([tail, 1], values: MLXArray(Int32(eocId))))
        }
        cols.append(MLX.concatenated(pieces, axis: 0))
    }
    return MLX.concatenated(cols, axis: 1)
}

/// Top-k masking: keep the ``topK`` highest-probability tokens, mask the rest
/// with ``-inf``.
private func higgsApplyTopK(_ logits: MLXArray, topK: Int) -> MLXArray {
    let v = logits.dim(-1)
    guard topK > 0, topK < v else { return logits }
    let probs = MLX.softmax(logits, axis: -1)
    let sortedAsc = MLX.sorted(probs, axis: -1) // ascending
    // kth-largest probability threshold (broadcastable to [N, 1]).
    let thresh = sortedAsc[0..., (v - topK)..<(v - topK + 1)]
    let below = probs .< thresh
    return MLX.where(below, MLXArray(-Float.infinity), logits)
}

/// Sample ``[N, V]`` logits independently per codebook -> ``[N]`` int32.
func higgsSampleIndependent(_ logits: MLXArray, temperature: Float, topK: Int?) -> MLXArray {
    if temperature <= 1e-5 || topK == 1 {
        return logits.argMax(axis: -1).asType(.int32)
    }
    var l = logits / Float(temperature)
    if let topK {
        l = higgsApplyTopK(l, topK: topK)
    }
    return MLXRandom.categorical(l, axis: -1).asType(.int32)
}

/// Run one delayed multi-codebook sampler step. Returns ``[N]`` int32 delayed
/// codes for this timestep.
func higgsSamplerStep(
    logits: MLXArray, // [N, V]
    state: inout HiggsSamplerState,
    temperature: Float,
    topK: Int?,
    bocId: Int,
    eocId: Int
) -> MLXArray {
    let n = state.numCodebooks
    precondition(logits.dim(0) == n, "logits shape \(logits.shape) incompatible with num_codebooks=\(n)")

    if state.generationDone {
        return MLXArray(Array(repeating: higgsStopCode, count: n))
    }

    var codes = higgsSampleIndependent(logits, temperature: temperature, topK: topK)

    if state.delayCount < n {
        let nextCodebook = state.delayCount + 1
        if nextCodebook < n {
            let positions = MLXArray(Array(0..<n)) // int32 [n]
            let tailMask = positions .>= Int32(nextCodebook)
            codes = MLX.where(tailMask, MLXArray(Int32(bocId)), codes)
        }
        state.delayCount += 1
    } else if let cd = state.eocCountdown {
        let next = cd - 1
        state.eocCountdown = next
        if next <= 0 { state.generationDone = true }
    } else {
        let first = Int(codes[0].item(Int32.self))
        if first == eocId {
            if n <= 2 {
                state.generationDone = true
            } else {
                state.eocCountdown = n - 2
            }
        }
    }

    if !state.generationDone {
        state.lastCodes = codes
    }
    return codes
}

/// Host-side stop detection for the delayed sampler, fed one row at a time
/// (possibly a row behind the GPU). Mirrors ``higgsSamplerStep``: no check
/// during the ``numCodebooks`` delay rows; once codebook 0 emits EOC the
/// remaining codebooks drain for ``numCodebooks - 2`` more rows.
struct HiggsStopTracker {
    let numCodebooks: Int
    let eocId: Int32
    private(set) var rows = 0
    private(set) var done = false
    private var countdown: Int? = nil

    init(numCodebooks: Int, eocId: Int32) {
        self.numCodebooks = numCodebooks
        self.eocId = eocId
    }

    mutating func observe(firstCode: Int32) {
        defer { rows += 1 }
        guard !done, rows >= numCodebooks else { return }
        if let cd = countdown {
            countdown = cd - 1
            if cd - 1 <= 0 { done = true }
        } else if firstCode == eocId {
            if numCodebooks <= 2 { done = true } else { countdown = numCodebooks - 2 }
        }
    }
}

/// Cuts raw codec frames into streamed waveform pieces. Each window is
/// decoded with ``contextFrames`` of neighbours on both sides (the acoustic
/// decoder is non-causal) and only its own span is kept, so the joined
/// pieces match a whole-utterance decode. Applies the 30 ms fade-in to the
/// first piece and the 15 ms fade-out to the last.
struct HiggsStreamEmitter {
    let streamFrames: Int
    let contextFrames: Int
    let sampleRate: Int
    private(set) var emittedFrames = 0

    init(streamFrames: Int, contextFrames: Int, sampleRate: Int) {
        self.streamFrames = streamFrames
        self.contextFrames = contextFrames
        self.sampleRate = sampleRate
    }

    /// A codec window to vocode: decode raw frames `[start, end)` and keep
    /// frames `[keepFrom, keepTo)` of the result.
    struct Window {
        let start: Int, end: Int, keepFrom: Int, keepTo: Int
        let fadeIn: Bool, fadeOut: Bool
    }

    /// The next window to decode, if enough frames are banked (or, when
    /// `final`, whatever is left). Advances past it.
    /// - Parameter availableFrames: raw frames whose every codebook is known.
    mutating func nextWindow(availableFrames: Int, final: Bool) -> Window? {
        let available = max(0, availableFrames)
        let end: Int
        if final {
            end = available
        } else {
            guard streamFrames != .max,
                  available - emittedFrames >= streamFrames + contextFrames
            else { return nil }
            end = emittedFrames + streamFrames
        }
        guard end > emittedFrames else { return nil }
        let window = Window(
            start: max(0, emittedFrames - contextFrames),
            end: final ? end : min(available, end + contextFrames),
            keepFrom: emittedFrames,
            keepTo: end,
            fadeIn: emittedFrames == 0,
            fadeOut: final
        )
        emittedFrames = end
        return window
    }

    /// Cuts a decoded window down to its own span and applies the fades.
    func piece(of window: Window, waveform wav: [Float]) -> [Float] {
        let hop = wav.count / (window.end - window.start)
        var piece = Array(wav[(window.keepFrom - window.start) * hop ..< (window.keepTo - window.start) * hop])
        if window.fadeIn {
            let nIn = min(piece.count, sampleRate * 30 / 1000)
            for i in 0 ..< nIn { piece[i] *= Float(i) / Float(nIn) }
        }
        if window.fadeOut {
            let nOut = min(piece.count, sampleRate * 15 / 1000)
            let start = piece.count - nOut
            for i in 0 ..< nOut { piece[start + i] *= 1 - Float(i) / Float(nOut) }
        }
        return piece
    }

    /// Synchronous convenience: plan, decode and cut in one call.
    mutating func take(availableFrames: Int, final: Bool, decode: (Int, Int) -> [Float]) -> [Float]? {
        guard let window = nextWindow(availableFrames: availableFrames, final: final) else { return nil }
        return piece(of: window, waveform: decode(window.start, window.end))
    }
}
