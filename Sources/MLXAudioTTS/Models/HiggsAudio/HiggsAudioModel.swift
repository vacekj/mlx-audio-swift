//
//  HiggsAudioModel.swift
//  MLXAudio
//
//  Higgs Audio v3 TTS (bosonai/higgs-tts-3-4b) for MLX. A Qwen3-4B decoder
//  with a fused multi-codebook (8 x 1026) audio head, a delay pattern, and a
//  bundled DAC-style acoustic decoder. Generation builds a prompt of
//  text/voice tokens plus delayed audio codes, runs the backbone on the
//  embedded prompt, then autoregressively samples delayed 8-codebook rows
//  which are reverse-delayed and vocoded to a 24 kHz waveform.
//
//  Ported from mlx_audio/tts/models/higgs_audio_v3 (Python). Supports
//  zero-shot synthesis and voice cloning; audio streams out while frames
//  are still being sampled.
//

import Foundation
@preconcurrency import MLX
import MLXNN
import HuggingFace
import Tokenizers
@preconcurrency import MLXLMCommon
import MLXAudioCore

// MARK: - Backbone (Qwen3, accepts continuous input embeddings)

final class HiggsAttention: Module {
    let args: HiggsAudioTextConfig
    let scale: Float

    /// q/k/v projections fused into one matmul (concatenated at load), so
    /// each decode step launches one kernel instead of three.
    @ModuleInfo(key: "qkv_proj") var wqkv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let rope: RoPE

    init(_ args: HiggsAudioTextConfig) {
        self.args = args
        let dim = args.hiddenSize
        let headDim = args.headDim
        self.scale = pow(Float(headDim), -0.5)
        self._wqkv.wrappedValue = Linear(dim, (args.attentionHeads + 2 * args.kvHeads) * headDim, bias: false)
        self._wo.wrappedValue = Linear(args.attentionHeads * headDim, dim, bias: false)
        self._qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        self._kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        self.rope = RoPE(dimensions: headDim, traditional: false, base: args.ropeTheta, scale: 1)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        let qSize = args.attentionHeads * args.headDim
        let kvSize = args.kvHeads * args.headDim
        let qkv = wqkv(x)
        var queries = qkv[.ellipsis, ..<qSize]
        var keys = qkv[.ellipsis, qSize ..< (qSize + kvSize)]
        var values = qkv[.ellipsis, (qSize + kvSize)...]

        queries = qNorm(queries.reshaped(B, L, args.attentionHeads, -1)).transposed(0, 2, 1, 3)
        keys = kNorm(keys.reshaped(B, L, args.kvHeads, -1)).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)

        if let cache {
            queries = rope(queries, offset: cache.offset)
            keys = rope(keys, offset: cache.offset)
            (keys, values) = cache.update(keys: keys, values: values)
        } else {
            queries = rope(queries)
            keys = rope(keys)
        }

        let output = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: mask
        ).transposed(0, 2, 1, 3).reshaped(B, L, -1)

        return wo(output)
    }
}

final class HiggsMLP: Module {
    /// gate and up projections fused into one matmul (concatenated at load).
    @ModuleInfo(key: "gate_up_proj") var gateUp: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    let hidden: Int

    init(dim: Int, hidden: Int) {
        self.hidden = hidden
        self._gateUp.wrappedValue = Linear(dim, 2 * hidden, bias: false)
        self._down.wrappedValue = Linear(hidden, dim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let gu = gateUp(x)
        return down(silu(gu[.ellipsis, ..<hidden]) * gu[.ellipsis, hidden...])
    }
}

final class HiggsTransformerBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: HiggsAttention
    @ModuleInfo(key: "mlp") var mlp: HiggsMLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ args: HiggsAudioTextConfig) {
        self._attention.wrappedValue = HiggsAttention(args)
        self._mlp.wrappedValue = HiggsMLP(dim: args.hiddenSize, hidden: args.intermediateSize)
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?) -> MLXArray {
        var r = attention(inputLayerNorm(x), mask: mask, cache: cache)
        let h = x + r
        r = mlp(postAttentionLayerNorm(h))
        return h + r
    }
}

/// Qwen3 backbone that runs on precomputed embeddings (text tokens are
/// embedded separately via ``embedTokenIds`` and concatenated with audio-code
/// embeddings before the forward pass).
final class HiggsBackbone: Module {
    let hiddenSize: Int
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [HiggsTransformerBlock]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ args: HiggsAudioTextConfig) {
        self.hiddenSize = args.hiddenSize
        self._embedTokens.wrappedValue = Embedding(embeddingCount: args.vocabSize, dimensions: args.hiddenSize)
        self.layers = (0..<args.hiddenLayers).map { _ in HiggsTransformerBlock(args) }
        // The Higgs checkpoint omits the final norm; it is loaded non-strictly
        // (weight stays at ones) to match the Python reference exactly.
        self._norm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    /// Forward on continuous embeddings ``[B, L, hidden]``.
    func callAsFunction(_ embeddings: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        let h = embeddings
        let mask = createAttentionMask(h: h, cache: cache?.first)
        var out = h
        for (i, layer) in layers.enumerated() {
            out = layer(out, mask: mask, cache: cache?[i])
        }
        return norm(out)
    }

    /// Embed a flat list of text token ids -> ``[L, hidden]``.
    func embedTokenIds(_ ids: [Int]) -> MLXArray {
        if ids.isEmpty {
            return MLXArray.zeros([0, hiddenSize])
        }
        let idx = MLXArray(ids) // [L], int32
        return embedTokens(idx) // [L, hidden]
    }
}

// MARK: - Model

public final class HiggsAudioModel: Module, SpeechGenerationModel, @unchecked Sendable {
    /// RNG seed for Higgs generation. Makes the *same* text reproducible; it
    /// does **not** by itself keep zero-shot timbre stable across different
    /// chunks (each chunk still invents a speaker). Pair with
    /// ``contextReferences`` for long-form consistency.
    public var generationSeed: UInt64 = 42

    /// Extra reference turns prepended after the primary ``refAudio`` (if any).
    /// Use the first generated chunk (waveform + its transcript) so later
    /// chunks clone that voice — Boson's recommended long-form pattern.
    /// Cleared by the caller between unrelated generations.
    public var contextReferences: [(audio: MLXArray, text: String?)] = []

    /// The most bits a weight may take. Checkpoints that use more are packed
    /// again while loading. nil keeps what a quantized checkpoint has, and
    /// brings a 16-bit one down to 8.
    public nonisolated(unsafe) static var maximumBits: Int?

    let configuration: HiggsAudioConfig

    @ModuleInfo(key: "backbone") var backbone: HiggsBackbone
    @ModuleInfo(key: "multimodal_embedding") var multimodalEmbedding: Embedding

    var codec: HiggsAudioCodec
    var tokenizer: Tokenizers.Tokenizer?

    // Special token ids resolved from the tokenizer's added vocab.
    private(set) var ttsTokenId: Int = 0
    private(set) var refAudioTokenId: Int = 0
    private(set) var textTokenId: Int = 0
    private(set) var audioTokenId: Int = 0
    private(set) var refTextTokenId: Int? = nil

    public init(_ config: HiggsAudioConfig) {
        self.configuration = config
        self._backbone.wrappedValue = HiggsBackbone(config.text)
        self._multimodalEmbedding.wrappedValue = Embedding(
            embeddingCount: config.numCodebooks * config.codebookSize,
            dimensions: config.text.hiddenSize
        )
        self.codec = HiggsAudioCodec(config)
    }

    // MARK: SpeechGenerationModel

    public var sampleRate: Int { configuration.sampleRate }

    public var defaultGenerationParameters: GenerateParameters {
        GenerateParameters(maxTokens: 2048, temperature: 0.8, topP: 1.0, topK: 50)
    }

    public func generate(
        text: String,
        voice: String?,
        refAudio: MLXArray?,
        refText: String?,
        language: String?,
        generationParameters: GenerateParameters
    ) async throws -> MLXArray {
        let samples = try await generateSamples(
            text: text,
            temperature: generationParameters.temperature,
            topK: generationParameters.topK > 0 ? generationParameters.topK : nil,
            maxTokens: generationParameters.maxTokens ?? 2048,
            refAudio: refAudio,
            refText: refText
        )
        return MLXArray(samples)
    }

    public func generateStream(
        text: String,
        voice: String?,
        refAudio: MLXArray?,
        refText: String?,
        language: String?,
        generationParameters: GenerateParameters
    ) -> AsyncThrowingStream<AudioGeneration, Error> {
        generateStream(
            text: text, voice: voice, refAudio: refAudio, refText: refText,
            language: language, generationParameters: generationParameters,
            streamingInterval: 1.0
        )
    }

    /// Streams the waveform while the backbone is still sampling: every
    /// ``streamingInterval`` seconds of codes are vocoded and yielded, so
    /// playback can start ~1-2 s in instead of after the whole chunk.
    public func generateStream(
        text: String,
        voice: String?,
        refAudio: MLXArray?,
        refText: String?,
        language: String?,
        generationParameters: GenerateParameters,
        streamingInterval: Double
    ) -> AsyncThrowingStream<AudioGeneration, Error> {
        let (stream, continuation) = AsyncThrowingStream<AudioGeneration, Error>.makeStream()
        let temp = generationParameters.temperature
        let topK = generationParameters.topK > 0 ? generationParameters.topK : nil
        let maxTokens = generationParameters.maxTokens ?? 2048
        // <= 0 means "no streaming" (one piece at the end), like other models.
        let streamFrames = streamingInterval > 0
            ? max(8, Int((streamingInterval * Double(Self.framesPerSecond)).rounded()))
            : Int.max
        let task = Task { @Sendable [weak self, continuation] in
            guard let self else { return }
            do {
                _ = try await self.generateSamples(
                    text: text, temperature: temp, topK: topK, maxTokens: maxTokens,
                    refAudio: refAudio, refText: refText,
                    streamFrames: streamFrames,
                    onAudio: { piece in continuation.yield(.audio(MLXArray(piece))) }
                )
                continuation.finish()
            } catch {
                continuation.finish(throwing: error)
            }
        }
        continuation.onTermination = { @Sendable _ in task.cancel() }
        return stream
    }

    // MARK: - Embedding helpers

    /// Sum the fused multi-codebook embeddings for delayed codes ``[..., N]``
    /// -> ``[..., hidden]``.
    private func embedAudioCodes(_ codes: MLXArray) -> MLXArray {
        let was1D = (codes.ndim == 1)
        var c = codes
        if was1D { c = c.expandedDimensions(axis: 0) } // [1, N]
        let n = configuration.numCodebooks
        let offsets = MLXArray(Array(0..<n)) * configuration.codebookSize // [N] int32
        let fused = c + offsets // [..., N]
        let emb = multimodalEmbedding(fused) // [..., N, hidden]
        return MLX.sum(emb, axes: [-2], keepDims: false) // [..., hidden]
    }

    /// Project hidden states to per-codebook logits ``[..., hidden]`` ->
    /// ``[..., N, V]``.
    private func audioLogits(_ hidden: MLXArray) -> MLXArray {
        let flat = multimodalEmbedding.asLinear(hidden) // [..., N*V]
        let v = configuration.codebookSize
        let leading = Array(hidden.shape.dropLast())
        return flat.reshaped(leading + [configuration.numCodebooks, v])
    }

    /// A reference-audio turn: delayed codes ``[L, N]`` plus an optional
    /// transcript, spliced into the prompt ahead of the main ``<|text|>`` turn.
    private struct HiggsReference {
        let delayedCodes: MLXArray
        let text: String?
    }

    /// Encoded reference codes memoized by the source MLXArray identity, so the
    /// same reference clip is encoded once and reused across all chunks of a
    /// reading (mirrors the Qwen3-TTS caching strategy).
    private var referenceCodesCache: [ObjectIdentifier: MLXArray] = [:]

    /// Keys/values of the most recent reference prefix (see ``generateSamples``).
    private var prefixCache: HiggsPrefixCache?

    /// Encode a reference waveform into delay-patterned Higgs codes
    /// ``[T + N - 1, N]``. ``refAudio`` is a 1-D waveform at 24 kHz.
    private func encodeReference(_ refAudio: MLXArray) throws -> MLXArray {
        if let cached = referenceCodesCache[ObjectIdentifier(refAudio)] {
            return cached
        }
        var wav = refAudio.asArray(Float.self)
        if wav.count < configuration.sampleRate {
            wav += [Float](repeating: 0, count: configuration.sampleRate - wav.count)
        }
        let waveform = MLXArray(wav).reshaped([1, -1, 1]).asType(.float32) // [1, T, 1]
        let codes = try codec.encode(waveform)[0].asType(.int32) // [T', 8]
        eval(codes)
        let delayed = higgsApplyDelayPattern(
            codes,
            bocId: configuration.bocTokenId,
            eocId: configuration.eocTokenId
        ) // [T' + N - 1, 8]
        eval(delayed)
        referenceCodesCache[ObjectIdentifier(refAudio)] = delayed
        return delayed
    }

    /// Build the prompt embedding sequence ``[1, L, hidden]`` for ``text``,
    /// optionally preceded by one or more reference turns. Layout mirrors the
    /// Python ``HiggsAudioV3PromptBuilder.build_prompt`` + ``_build_prompt_embeddings``:
    /// ``<|tts|>`` then, per reference, ``[<|ref_text|> refText]? <|ref_audio|>``
    /// followed by the delayed reference codes, then ``<|text|>`` + text + ``<|audio|>``.
    /// Returns the prompt embeddings plus the length of the reference prefix
    /// (everything before the ``<|text|>`` turn), which is identical for every
    /// chunk read with the same voice.
    private func buildPromptEmbeddings(text: String, references: [HiggsReference]) -> (embeddings: MLXArray, prefixLength: Int) {
        let placeholder = configuration.audioTokenId // -100
        var ids: [Int] = [ttsTokenId]
        var segments: [(start: Int, codes: MLXArray)] = []

        for ref in references {
            if let rid = refTextTokenId, let refText = ref.text, !refText.isEmpty {
                ids.append(rid)
                ids.append(contentsOf: tokenizer!.encode(text: refText, addSpecialTokens: false))
            }
            ids.append(refAudioTokenId)
            let start = ids.count
            let numRows = ref.delayedCodes.dim(0)
            ids.append(contentsOf: Array(repeating: placeholder, count: numRows))
            segments.append((start, ref.delayedCodes))
        }

        let prefixLength = ids.count
        ids.append(textTokenId)
        ids.append(contentsOf: tokenizer!.encode(text: text, addSpecialTokens: false))
        ids.append(audioTokenId)

        // Walk the id list, emitting text-token embeddings between audio segments
        // and fused multi-codebook embeddings for the reference code spans. The
        // -100 placeholders are never embedded: they only mark the code span.
        var pieces: [MLXArray] = []
        var cursor = 0
        for (start, codes) in segments {
            if start > cursor {
                pieces.append(backbone.embedTokenIds(Array(ids[cursor..<start])))
            }
            pieces.append(embedAudioCodes(codes))
            cursor = start + codes.dim(0)
        }
        if cursor < ids.count {
            pieces.append(backbone.embedTokenIds(Array(ids[cursor..<ids.count])))
        }

        let nonEmpty = pieces.filter { $0.dim(0) > 0 }
        let full = MLX.concatenated(nonEmpty, axis: 0) // [L, hidden]
        return (full.expandedDimensions(axis: 0), prefixLength) // [1, L, hidden]
    }

    /// Codec round-trip for validation: encode a reference waveform to codes,
    /// then decode it back to a waveform. Used to verify the encode path is
    /// faithful (decode is already exercised by zero-shot synthesis).
    public func reconstructReference(_ refAudio: MLXArray) throws -> MLXArray {
        let delayed = try encodeReference(refAudio) // [L, N]
        let raw = higgsReverseDelayPattern(delayed) // [T, N]
        return codec.decode(raw) // [T*960]
    }

    // MARK: - Generation core

    /// Text that ends without sentence punctuation (a heading, a list item)
    /// often fails to elicit the end-of-audio token and the model keeps
    /// talking. Closing it with a period makes it stop cleanly.
    static func withTerminalPunctuation(_ text: String) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let closers: Set<Character> = ["\"", "'", "”", "’", ")", "]", "»"]
        let core = trimmed.reversed().drop { closers.contains($0) }
        guard let last = core.first else { return trimmed }
        let terminal: Set<Character> = [".", "!", "?", "…", ";", ":", "。", "！", "？"]
        return terminal.contains(last) ? trimmed : trimmed + "."
    }

    /// Upper bound on sampled rows for a text: generous for slow, expressive
    /// delivery (~7 characters/s plus 3 s), so a missed end-of-audio token
    /// costs seconds of babble instead of the full 80 s token limit.
    /// Inline control tags (`<|emotion:…|>`) are not spoken and don't count.
    static func rowBudget(for text: String) -> Int {
        let spoken = text.replacingOccurrences(of: #"<\|[^|]*\|>"#, with: "", options: .regularExpression)
        let seconds = Double(spoken.count) / 7 + 3
        return Int(seconds * Double(framesPerSecond))
    }

    /// Codec frame rate (24 kHz / 960-sample hop).
    static let framesPerSecond = 25

    /// Frames of codec context decoded on each side of a streamed window and
    /// then discarded. The acoustic decoder is non-causal, so a window needs
    /// neighbours to match a whole-utterance decode at its edges.
    static let streamContextFrames = 12

    private func generateSamples(
        text: String,
        temperature: Float,
        topK: Int?,
        maxTokens: Int,
        refAudio: MLXArray?,
        refText: String?,
        streamFrames: Int = Int.max,
        onAudio: (([Float]) -> Void)? = nil
    ) async throws -> [Float] {
        guard tokenizer != nil else {
            throw AudioGenerationError.modelNotInitialized("Tokenizer not loaded")
        }

        // Same seed ⇒ same text is reproducible. Different chunk text still
        // diverges unless ``contextReferences`` (prior audio) anchors the voice.
        MLXRandom.seed(generationSeed)

        var references: [HiggsReference] = []
        var referenceAudio: [MLXArray] = []
        if let refAudio {
            references.append(HiggsReference(delayedCodes: try encodeReference(refAudio), text: refText))
            referenceAudio.append(refAudio)
        }
        for ctx in contextReferences {
            references.append(HiggsReference(delayedCodes: try encodeReference(ctx.audio), text: ctx.text))
            referenceAudio.append(ctx.audio)
        }
        let spokenText = Self.withTerminalPunctuation(text)
        let rowLimit = min(maxTokens, Self.rowBudget(for: spokenText) + configuration.numCodebooks)
        let (promptEmbeds, prefixLength) = buildPromptEmbeddings(text: spokenText, references: references)

        let cache: [KVCache] = (0..<configuration.text.hiddenLayers).map { _ in KVCacheSimple() }

        // The reference turns (clone clip + voice lock) are the same for every
        // chunk of a reading, so their keys/values are computed once and
        // reused; each chunk only prefills its own text.
        let prefixKey = HiggsPrefixKey(
            audio: referenceAudio.map(ObjectIdentifier.init),
            texts: references.map(\.text),
            length: prefixLength
        )
        if prefixLength > 0 {
            if prefixCache?.key != prefixKey {
                let prefixCaches: [KVCache] = (0..<configuration.text.hiddenLayers).map { _ in KVCacheSimple() }
                _ = backbone(promptEmbeds[0..., ..<prefixLength, 0...], cache: prefixCaches)
                let states = prefixCaches.map(\.state)
                eval(states.flatMap { $0 })
                prefixCache = HiggsPrefixCache(key: prefixKey, retained: referenceAudio, layers: states)
            }
            for (layerCache, kv) in zip(cache, prefixCache!.layers) {
                _ = layerCache.update(keys: kv[0], values: kv[1])
            }
        }

        // Prefill the chunk's own text; take the last position's hidden state.
        let hidden = backbone(promptEmbeds[0..., prefixLength..., 0...], cache: cache) // [1, S, hidden]
        var lastHidden = hidden[0..., -1, 0...] // [1, hidden]
        asyncEval(lastHidden)

        let n = configuration.numCodebooks
        let bocId = Int32(configuration.bocTokenId)
        let positions = MLXArray(Array(0..<n)) // int32 [n]
        var tracker = HiggsStopTracker(numCodebooks: n, eocId: Int32(configuration.eocTokenId))
        var rows: [[Int32]] = []
        var pending: MLXArray? = nil
        var enqueued = 0

        var emitter = HiggsStreamEmitter(
            streamFrames: streamFrames,
            contextFrames: Self.streamContextFrames,
            sampleRate: configuration.sampleRate
        )
        var output: [Float] = []
        /// Builds the (lazy) waveform for raw frames `[start, end)`.
        func vocode(_ start: Int, _ end: Int) -> MLXArray {
            var flat: [Int32] = []
            flat.reserveCapacity((end - start) * n)
            for t in start ..< end { for c in 0 ..< n { flat.append(rows[t + c][c]) } }
            return codec.decode(MLXArray(flat, [end - start, n]))
        }
        // A window being vocoded on the GPU, collected one step later so the
        // decode overlaps sampling instead of stalling the queue.
        var inFlight: (window: HiggsStreamEmitter.Window, wav: MLXArray)? = nil
        func collect() {
            guard let job = inFlight else { return }
            inFlight = nil
            let piece = emitter.piece(of: job.window, waveform: job.wav.asArray(Float.self))
            output += piece
            onAudio?(piece)
        }

        // Pipelined decode loop: queue row t+1 on the GPU before reading row t
        // back, so the per-step host sync never leaves the GPU idle. The stop
        // check is therefore one row behind; the extra row is discarded.
        while true {
            try GenerationCheckpoint.pass()
            var next: MLXArray? = nil
            if enqueued < rowLimit {
                let logits = audioLogits(lastHidden)[0] // [N, V]
                var codes = higgsSampleIndependent(logits, temperature: temperature, topK: topK)
                if enqueued + 1 < n {
                    // Delay pattern: codebooks that have not started yet emit BOC.
                    codes = MLX.where(positions .>= Int32(enqueued + 1), MLXArray(bocId), codes)
                }
                let nextEmbed = embedAudioCodes(codes).expandedDimensions(axis: 0) // [1, 1, hidden]
                lastHidden = backbone(nextEmbed, cache: cache)[0..., -1, 0...]
                asyncEval(codes, lastHidden)
                next = codes
                enqueued += 1
            }
            collect()
            if let row = pending {
                let values = row.asArray(Int32.self)
                rows.append(values)
                tracker.observe(firstCode: values[0])
                if tracker.done { break }
                if let window = emitter.nextWindow(availableFrames: rows.count - n + 1, final: false) {
                    let wav = vocode(window.start, window.end)
                    asyncEval(wav)
                    inFlight = (window, wav)
                }
            }
            guard let next else { break }
            pending = next
        }
        collect()

        Memory.clearCache()

        guard rows.count >= n else {
            throw AudioGenerationError.generationFailed("Higgs produced too few frames (\(rows.count))")
        }
        if let window = emitter.nextWindow(availableFrames: rows.count - n + 1, final: true) {
            inFlight = (window, vocode(window.start, window.end))
            collect()
        }
        Memory.clearCache()
        return output
    }

    // MARK: - Weight loading

    /// Map the Higgs checkpoint layout onto this module's parameters.
    func sanitize(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (key, value) in weights {
            if key.hasPrefix("tied.embedding.text_embedding.") {
                let rest = String(key.dropFirst("tied.embedding.text_embedding.".count))
                out["backbone.embed_tokens." + rest] = value
            } else if key.hasPrefix("body.layers.") {
                out["backbone.layers." + String(key.dropFirst("body.layers.".count))] = value
            } else if key.hasPrefix("body.norm.") {
                out["backbone.norm." + String(key.dropFirst("body.norm.".count))] = value
            } else if key.hasPrefix("tied.embedding.modality_embeddings.0.embedding.") {
                out["multimodal_embedding." + String(key.dropFirst("tied.embedding.modality_embeddings.0.embedding.".count))] = value
            } else if key.hasPrefix("tied.embedding.modality_embeddings.0.model.") {
                continue // codec tensors — loaded separately
            } else if key.hasPrefix("tied.head.") {
                continue
            } else {
                out[key] = value
            }
        }
        // Fuse q/k/v and gate/up weights to match the fused Linear layers.
        // Concatenating rows of [out, in] weights is exact.
        let fusions: [(parts: [String], fused: String)] = [
            (["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "self_attn.qkv_proj"),
            (["mlp.gate_proj", "mlp.up_proj"], "mlp.gate_up_proj"),
        ]
        let layerPrefixes = Set(out.keys.compactMap { key -> String? in
            guard key.hasPrefix("backbone.layers."), let range = key.range(of: ".self_attn.q_proj.weight") else { return nil }
            return String(key[..<range.lowerBound])
        })
        // Quantized checkpoints pack each row on its own, so their scales and
        // biases join the same way.
        for prefix in layerPrefixes {
            for fusion in fusions {
                for tensor in ["weight", "scales", "biases"] {
                    let keys = fusion.parts.map { "\(prefix).\($0).\(tensor)" }
                    let parts = keys.compactMap { out[$0] }
                    guard parts.count == keys.count else { continue }
                    out["\(prefix).\(fusion.fused).\(tensor)"] = MLX.concatenated(parts, axis: 0)
                    keys.forEach { out.removeValue(forKey: $0) }
                }
            }
        }
        return out
    }

    /// Resolve the special Higgs token ids from the tokenizer's added vocab.
    private func resolveSpecialTokens() throws {
        guard let tokenizer else {
            throw AudioGenerationError.modelNotInitialized("Tokenizer not loaded")
        }
        func id(_ token: String) throws -> Int {
            guard let v = tokenizer.convertTokenToId(token) else {
                throw AudioGenerationError.modelNotInitialized("Tokenizer missing Higgs token: \(token)")
            }
            return v
        }
        ttsTokenId = try id("<|tts|>")
        refAudioTokenId = try id("<|ref_audio|>")
        textTokenId = try id("<|text|>")
        audioTokenId = try id("<|audio|>")
        refTextTokenId = tokenizer.convertTokenToId("<|ref_text|>")
    }

    // MARK: - Loading

    public static func fromPretrained(_ modelRepo: String, cache: HubCache = .default) async throws -> HiggsAudioModel {
        let hfToken = ProcessInfo.processInfo.environment["HF_TOKEN"]
            ?? Bundle.main.object(forInfoDictionaryKey: "HF_TOKEN") as? String
        guard let repoID = Repo.ID(rawValue: modelRepo) else {
            throw AudioGenerationError.invalidInput("Invalid repository ID: \(modelRepo)")
        }
        let modelDir = try await ModelUtils.resolveOrDownloadModel(
            repoID: repoID, requiredExtension: ".safetensors", hfToken: hfToken, cache: cache
        )
        return try await fromModelDirectory(modelDir, cache: cache)
    }

    public static func fromModelDirectory(_ modelDir: URL, cache: HubCache = .default) async throws -> HiggsAudioModel {
        // Config
        let configData = try Data(contentsOf: modelDir.appendingPathComponent("config.json"))
        let configJSON = try JSONSerialization.jsonObject(with: configData) as? [String: Any] ?? [:]
        let config = HiggsAudioConfig(configJSON: configJSON)

        let model = HiggsAudioModel(config)

        // Weights (single combined safetensors shard for this checkpoint).
        var allWeights = try loadHiggsWeights(from: modelDir)

        // TTS model weights (backbone + multimodal embedding + final norm).
        var sanitized = model.sanitize(allWeights)

        // Codec weights (decode path), extracted from the same shard. The codec
        // is a child module of the model, so its keys are loaded together with
        // the rest under the ``codec.`` prefix.
        for (k, v) in higgsCodecWeights(in: allWeights) where !HiggsAudioCodec.isEncoder(k) {
            sanitized["codec." + k] = v
        }
        model.codec.encoderWeights = {
            higgsCodecWeights(in: try loadHiggsWeights(from: modelDir)).filter { HiggsAudioCodec.isEncoder($0.key) }
        }

        if let quantization = configJSON["quantization"] as? [String: Any],
           let groupSize = quantization["group_size"] as? Int,
           let bits = quantization["bits"] as? Int
        {
            let quantized = Set(sanitized.keys.filter { $0.hasSuffix(".scales") }.map { String($0.dropLast(7)) })
            quantize(model: model) { path, _ in
                quantized.contains(path) ? (groupSize, bits, .affine) : nil
            }
        }

        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
        // Drop the raw tensors before materializing the fused ones so peak
        // memory stays near one copy of the weights.
        allWeights = [:]
        sanitized = [:]
        // Every step reads all the weights, so memory bandwidth sets the speed:
        // 8 bits read aloud about twice as fast as the 16 bits of the
        // checkpoint. One layer at a time, so only one is ever in memory twice.
        let bits = maximumBits ?? 8
        if maximumBits != nil {
            // The largest tensor by far, so while nothing else is loaded.
            repack(model.backbone, bits: bits) { $0 == "embed_tokens" }
            eval(model.backbone.embedTokens)
            Memory.clearCache()
        }
        for layer in model.backbone.layers {
            quantize(model: layer, groupSize: 64, bits: bits, filter: { _, module in !(module is Quantized) })
            if maximumBits != nil { repack(layer, bits: bits) }
            eval(layer)
            Memory.clearCache()
        }
        eval(model)

        // Tokenizer + special tokens.
        model.tokenizer = try await AutoTokenizer.from(modelFolder: modelDir)
        try model.resolveSpecialTokens()

        return model
    }

    /// Packs layers that take more than `bits` per weight into that many.
    private static func repack(_ module: Module, bits: Int, where isIncluded: (String) -> Bool = { _ in true }) {
        func unpacked(_ layer: any Quantized, _ weight: MLXArray, _ scales: MLXArray, _ biases: MLXArray?) -> MLXArray {
            dequantized(weight, scales: scales, biases: biases, groupSize: layer.groupSize, bits: layer.bits, mode: layer.mode)
        }
        let updates = module.leafModules().flattened().filter { isIncluded($0.0) }.compactMap { path, layer -> (String, Module)? in
            switch layer {
            case let layer as QuantizedLinear where layer.bits > bits:
                (path, QuantizedLinear(
                    weight: unpacked(layer, layer.weight, layer.scales, layer.biases), bias: layer.bias, bits: bits
                ))
            case let layer as QuantizedEmbedding where layer.bits > bits:
                (path, QuantizedEmbedding(weight: unpacked(layer, layer.weight, layer.scales, layer.biases), bits: bits))
            default: nil
            }
        }
        module.update(modules: ModuleChildren.unflattened(updates))
    }
}

private func higgsCodecWeights(in weights: [String: MLXArray]) -> [String: MLXArray] {
    let prefix = "tied.embedding.modality_embeddings.0.model."
    var raw: [String: MLXArray] = [:]
    for (key, value) in weights where key.hasPrefix(prefix) {
        raw[String(key.dropFirst(prefix.count))] = value
    }
    return HiggsAudioCodec.sanitize(raw)
}

private func loadHiggsWeights(from directory: URL) throws -> [String: MLXArray] {
    let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
    var weights: [String: MLXArray] = [:]
    for file in files where file.pathExtension == "safetensors" {
        let w = try MLX.loadArrays(url: file)
        weights.merge(w) { _, new in new }
    }
    return weights
}

/// Identity of a prompt's reference prefix: which audio arrays (by object),
/// their transcripts, and the resulting token length.
private struct HiggsPrefixKey: Equatable {
    let audio: [ObjectIdentifier]
    let texts: [String?]
    let length: Int
}

private struct HiggsPrefixCache {
    let key: HiggsPrefixKey
    /// Keeps the keyed arrays alive so their object identities stay unique.
    let retained: [MLXArray]
    /// Per-layer ``[keys, values]`` for the prefix.
    let layers: [[MLXArray]]
}
