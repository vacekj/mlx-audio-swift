import CryptoKit
import Foundation
import HuggingFace
import Xet

public extension HubClient {
    /// `downloadSnapshot` into the Hub cache, with large files fetched over Xet.
    ///
    /// swift-huggingface only uses Xet when it writes to an explicit
    /// destination; snapshots that stay in the cache always go through a single
    /// HTTP stream. This puts the large files in the cache over Xet first, then
    /// lets `downloadSnapshot` fetch the small ones and link everything up. If
    /// Xet fails, `downloadSnapshot` continues the same partial files over HTTP.
    func downloadSnapshotOverXet(
        of repoID: Repo.ID,
        revision: String = "main",
        matching globs: [String] = [],
        progressHandler: (@MainActor @Sendable (Progress) -> Void)? = nil
    ) async throws -> URL {
        var floor = 0.0
        if let cache {
            do {
                floor = try await XetTransfer(
                    client: self, cache: cache, repoID: repoID, revision: revision, globs: globs
                ).run(progressHandler: progressHandler)
            } catch {
                try Task.checkCancellation()
                if error is CancellationError { throw error }
            }
        }
        // The snapshot counts from zero again until it has linked the files
        // fetched above; don't let the bar jump back.
        var forward: (@MainActor @Sendable (Progress) -> Void)?
        if let progressHandler {
            let minimum = floor
            forward = { progress in
                if progress.fractionCompleted >= minimum { progressHandler(progress) }
            }
        }
        return try await downloadSnapshot(
            of: repoID,
            kind: .model,
            revision: revision,
            matching: globs,
            progressHandler: forward
        )
    }
}

/// Fetches a repository's large files into the Hub cache with Xet.
///
/// Each file is fetched in fixed segments, several at a time. A finished
/// segment is appended to `<etag>.incomplete` once everything before it is
/// there, so that file is always a valid prefix which either transport can
/// resume. Segments that finish early wait next to it, and only the ones in
/// flight are lost to a cancellation or a crash.
struct XetTransfer {
    /// Smaller files aren't worth the extra round trips.
    static let minimumBytes: Int64 = 16 << 20
    static let segmentBytes: Int64 = 16 << 20
    static let concurrentSegments = 8

    let client: HubClient
    let cache: HubCache
    let repoID: Repo.ID
    let revision: String
    let globs: [String]

    private struct Entry: Decodable {
        struct LFS: Decodable { let oid: String }
        let type: String
        let path: String
        let size: Int64
        let lfs: LFS?
        let xetHash: String?
    }

    /// Returns the fraction of the matching files that is now in the cache.
    func run(progressHandler: (@MainActor @Sendable (Progress) -> Void)?) async throws -> Double {
        let token = await client.bearerToken
        let files = try await listFiles(token: token)
        let total = files.reduce(0) { $0 + $1.size }
        let large = files.filter { $0.xetHash != nil && $0.lfs != nil && $0.size >= Self.minimumBytes }
        guard total > 0, !large.isEmpty else { return 0 }

        let counter = ByteCounter()
        var reporter: Task<Void, Never>?
        if let progressHandler {
            reporter = Task { @MainActor in
                let progress = Progress(totalUnitCount: total)
                while !Task.isCancelled {
                    progress.completedUnitCount = min(total, counter.value)
                    progressHandler(progress)
                    try? await Task.sleep(for: .milliseconds(200))
                }
            }
        }
        defer { reporter?.cancel() }

        let refreshURL = client.host.appending(path: "api/models/\(repoID)/xet-read-token/\(revision)")
        try await Xet.withDownloader(refreshURL: refreshURL, hubToken: token) { downloader in
            for file in large {
                try await fetch(file, with: downloader, counter: counter)
            }
        }
        return Double(large.reduce(0) { $0 + $1.size }) / Double(total)
    }

    private func listFiles(token: String?) async throws -> [Entry] {
        var url = client.host.appending(path: "api/models/\(repoID)/tree/\(revision)")
        url.append(queryItems: [URLQueryItem(name: "recursive", value: "true")])
        // Runs before every snapshot lookup, so it must give up quickly offline.
        var request = URLRequest(url: url, timeoutInterval: 15)
        if let token { request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
        let (data, response) = try await URLSession.shared.data(for: request)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw URLError(.badServerResponse) }
        return try JSONDecoder().decode([Entry].self, from: data).filter { entry in
            entry.type == "file" && (globs.isEmpty || globs.contains { fnmatch($0, entry.path, 0) == 0 })
        }
    }

    private func fetch(_ file: Entry, with downloader: XetDownloader, counter: ByteCounter) async throws {
        guard let etag = file.lfs?.oid, let fileID = file.xetHash else { return }
        let blob = try cache.blobPath(repo: repoID, kind: .model, etag: etag)
        let incomplete = try cache.incompleteBlobPath(repo: repoID, kind: .model, etag: etag)
        let lock = try await BlobLock(path: cache.lockPath(for: blob).appendingPathExtension("lock"))
        defer { lock.unlock() }

        let files = FileManager.default
        guard !files.fileExists(atPath: blob.path) else {
            removeSegments(of: etag, in: blob.deletingLastPathComponent())
            counter.add(file.size)
            return
        }
        try files.createDirectory(at: blob.deletingLastPathComponent(), withIntermediateDirectories: true)
        removeAbandonedStagingFiles(in: blob.deletingLastPathComponent())

        var assembly = try BlobAssembly(url: incomplete, size: file.size)
        counter.add(assembly.offset)

        try await withThrowingTaskGroup(of: Int64.self) { group in
            var next = assembly.offset
            var running = 0
            while assembly.offset < file.size {
                while running < Self.concurrentSegments, next < file.size {
                    let start = next
                    // Segments sit on a fixed grid, so ones left by an earlier
                    // run line up with this run's.
                    let end = min(file.size, (start / Self.segmentBytes + 1) * Self.segmentBytes)
                    next = end
                    let part = Self.partURL(of: incomplete, start: start)
                    if Self.fileSize(part) == end - start {
                        counter.add(end - start)
                        group.addTask { start }
                    } else {
                        group.addTask {
                            let segment = counter.segment()
                            do {
                                try await downloader.download(
                                    fileID,
                                    byteRange: UInt64(start) ..< UInt64(end),
                                    to: part,
                                    progress: { completed, _ in segment.update(completed) }
                                )
                            } catch {
                                segment.update(0)
                                throw error
                            }
                            return start
                        }
                    }
                    running += 1
                }
                guard try await group.next() != nil else { break }
                running -= 1
                while assembly.offset < file.size {
                    let part = Self.partURL(of: incomplete, start: assembly.offset)
                    let expected = min(file.size, (assembly.offset / Self.segmentBytes + 1) * Self.segmentBytes)
                        - assembly.offset
                    guard Self.fileSize(part) == expected else { break }
                    try assembly.append(contentsOf: part)
                    try files.removeItem(at: part)
                }
            }
        }

        // The LFS object ID is the file's SHA-256.
        guard assembly.offset == file.size, try assembly.finish() == etag else {
            try? files.removeItem(at: incomplete)
            throw ModelUtilsError.incompleteDownload(repoID.description)
        }
        try files.moveItem(at: incomplete, to: blob)
    }

    /// Ends in `.incomplete` so cache scans and cancellation treat it like any
    /// other partial download.
    static func partURL(of incomplete: URL, start: Int64) -> URL {
        incomplete.deletingPathExtension().appendingPathExtension("\(start).incomplete")
    }

    private static func fileSize(_ url: URL) -> Int64? {
        (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value
    }

    /// Segments left over when plain HTTP finished a file that Xet had started.
    private func removeSegments(of etag: String, in directory: URL) {
        let files = FileManager.default
        let entries = (try? files.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        for entry in entries
            where entry.lastPathComponent.hasPrefix("\(etag).") && entry.pathExtension == "incomplete"
        {
            try? files.removeItem(at: entry)
        }
    }

    /// Xet deletes its own staging files, except when the process is killed.
    private func removeAbandonedStagingFiles(in directory: URL) {
        let files = FileManager.default
        let entries = (try? files.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: [.contentModificationDateKey]
        )) ?? []
        for entry in entries where entry.lastPathComponent.hasPrefix(".xet-") {
            let modified = (try? entry.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
            // A recent one may belong to another process.
            if let modified, modified.timeIntervalSinceNow < -600 { try? files.removeItem(at: entry) }
        }
    }
}

// MARK: - Pieces

/// The growing prefix of a file, hashed as it is written.
private struct BlobAssembly {
    private let handle: FileHandle
    private var hash = SHA256()
    private(set) var offset: Int64 = 0

    private static let bufferBytes = 8 << 20

    init(url: URL, size: Int64) throws {
        if !FileManager.default.fileExists(atPath: url.path) {
            FileManager.default.createFile(atPath: url.path, contents: nil)
        }
        handle = try FileHandle(forUpdating: url)
        while let data = try handle.read(upToCount: Self.bufferBytes), !data.isEmpty {
            try Task.checkCancellation()
            hash.update(data: data)
            offset += Int64(data.count)
        }
        if offset > size {
            try handle.truncate(atOffset: 0)
            hash = SHA256()
            offset = 0
        }
    }

    mutating func append(contentsOf url: URL) throws {
        let part = try FileHandle(forReadingFrom: url)
        defer { try? part.close() }
        while let data = try part.read(upToCount: Self.bufferBytes), !data.isEmpty {
            try handle.write(contentsOf: data)
            hash.update(data: data)
            offset += Int64(data.count)
        }
    }

    /// Closes the file and returns its SHA-256 in hex.
    func finish() throws -> String {
        try handle.close()
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

/// Bytes on disk or in flight, summed over concurrent segments.
private final class ByteCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var bytes: Int64 = 0

    var value: Int64 { lock.withLock { bytes } }
    func add(_ count: Int64) { lock.withLock { bytes += count } }
    func segment() -> Segment { Segment(counter: self) }

    /// One segment's running count, so a failed segment can take its bytes back.
    final class Segment: @unchecked Sendable {
        private let counter: ByteCounter
        private var reported: Int64 = 0

        init(counter: ByteCounter) { self.counter = counter }

        func update(_ completed: Int64) {
            counter.lock.withLock {
                counter.bytes += completed - reported
                reported = completed
            }
        }
    }
}

/// The same `flock` swift-huggingface and the Python client take on a blob.
private struct BlobLock {
    private let descriptor: Int32

    init(path: URL) async throws {
        try FileManager.default.createDirectory(
            at: path.deletingLastPathComponent(), withIntermediateDirectories: true
        )
        descriptor = open(path.path, O_CREAT | O_RDWR, 0o644)
        guard descriptor >= 0 else { throw POSIXError(.init(rawValue: errno) ?? .EIO) }
        do {
            while flock(descriptor, LOCK_EX | LOCK_NB) != 0 {
                try await Task.sleep(for: .seconds(1))
            }
        } catch {
            close(descriptor)
            throw error
        }
    }

    func unlock() {
        flock(descriptor, LOCK_UN)
        close(descriptor)
    }
}
