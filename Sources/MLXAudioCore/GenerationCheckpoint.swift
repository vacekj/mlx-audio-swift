import Foundation

/// A point between two steps of a generation where the host app may hold it.
///
/// iOS refuses GPU work from an app in the background, and MLX ends the process
/// when a command buffer is refused. Models call ``pass()`` once per step, so
/// the app can stop a long generation there and let it go on later.
public enum GenerationCheckpoint {
    /// Runs at every checkpoint and may block. Set once, at launch.
    nonisolated(unsafe) public static var onPass: (@Sendable () throws -> Void)?

    /// Throws `CancellationError` when the task was cancelled.
    public static func pass() throws {
        try Task.checkCancellation()
        try onPass?()
    }
}
