// Runs the model on a stream of frames (recorded clip or phone camera), always taking the newest one.
import CoreML
import ImageIO
import Metal
import QuartzCore
import UIKit

struct CameraState {
    var pitchDown: Float
    var roll: Float
    var coverage: Float          // share of the model's input covered by the phone image
    var focal: Float
    var width: Int
    var height: Int
}

struct SourceItem {
    var input: PipelineInput
    var index: Int
    var captured: Double         // CACurrentMediaTime base: when the camera delivered (or would have delivered) it
    var decodeMs: Double
    var picture: () -> UIImage?  // the frame to show beside the result (valid after the model ran)
    var camera: CameraState?
}

protocol FrameSource: AnyObject {
    func start() throws
    func stop()
    /// The newest frame not yet processed, or nil if there is none.
    func next() throws -> SourceItem?
}

struct Clip: Codable, Identifiable {
    var name: String
    var description: String
    var times: [Double]            // seconds from the first frame (about 12 per second)
    var proj: [Float]              // one fixed calibration per clip
    var projDouble: [Double]
    var id: String { name }
    var duration: Double { (times.last ?? 0) + 1.0 / 12 }

    /// The newest frame the camera would have delivered `elapsed` seconds into the (looping) clip.
    func frame(at elapsed: Double) -> Int {
        let t = elapsed.truncatingRemainder(dividingBy: duration)
        return max((times.lastIndex { $0 <= t }) ?? 0, 0)
    }

    func url(_ index: Int) -> URL? {
        Bundle.main.url(forResource: String(format: "%04d", index), withExtension: "jpg", subdirectory: "Video/\(name)")
    }

    static func all() -> [Clip] {
        guard let u = Bundle.main.url(forResource: "clips", withExtension: "json", subdirectory: "Video"),
              let d = try? Data(contentsOf: u) else { return [] }
        return (try? JSONDecoder().decode([Clip].self, from: d)) ?? []
    }
}

func decodeImage(_ url: URL) -> CGImage? {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
    return CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCacheImmediately: true] as CFDictionary)
}

/// A decoded 800x450 frame as model input: the bottom 448 rows, drawn straight into the BGRA pixel buffer.
struct VideoInput: PipelineInput {
    let image: CGImage
    let proj: [Float]
    let projDouble: [Double]

    func fill(_ pixelBuffer: CVPixelBuffer) {
        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
        let context = CGContext(data: CVPixelBufferGetBaseAddress(pixelBuffer), width: OccGrid.imageW, height: OccGrid.imageH,
                                bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(pixelBuffer),
                                space: image.colorSpace ?? CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue)
        context?.interpolationQuality = .none
        // Core Graphics counts rows from the bottom: drawing at y = 0 drops the top 2 rows, as the training crop does.
        context?.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
    }
}

/// A recorded clip. `clockStart` is the playback start shared with the screen; with `everyFrame` the model sets the pace.
final class ClipSource: FrameSource {
    private let clip: Clip
    private let everyFrame: Bool
    private let clockStart: Shared<Double?>
    private var last = -1

    init(clip: Clip, everyFrame: Bool, clockStart: Shared<Double?>) {
        self.clip = clip
        self.everyFrame = everyFrame
        self.clockStart = clockStart
    }

    func start() throws {}
    func stop() {}

    func next() throws -> SourceItem? {
        guard let t0 = clockStart.value else { return nil }
        let begin = CACurrentMediaTime()
        let index = everyFrame ? (last + 1) % clip.times.count : clip.frame(at: begin - t0)
        if index == last { return nil }
        last = index
        guard let url = clip.url(index), let image = decodeImage(url) else {
            throw OccError.message("cannot read frame \(index) of \(clip.name)")
        }
        let loops = ((begin - t0) / clip.duration).rounded(.down)
        return SourceItem(input: VideoInput(image: image, proj: clip.proj, projDouble: clip.projDouble), index: index,
                          captured: everyFrame ? begin : t0 + loops * clip.duration + clip.times[index],
                          decodeMs: 1000 * (CACurrentMediaTime() - begin), picture: { UIImage(cgImage: image) }, camera: nil)
    }
}

struct LiveResult {
    var index: Int
    var frame: UIImage?
    var top: UIImage?
    var voxels: [SIMD4<Float>]
    var decodeMs: Double
    var modelMs: Double
    var captured: Double
    var finished: Double           // CACurrentMediaTime
    var camera: CameraState?
}

struct LiveSettings: Equatable {
    var clip = 0
    var unitKey = "cpu"            // fastest Core ML setting measured on the iPhone 15 Pro
    var fast = true
    var everyFrame = false
}

final class LiveEngine: @unchecked Sendable {
    private let queue = DispatchQueue(label: "occbench.live", qos: .userInteractive)
    private let lock = NSLock()
    private var generation = 0
    private var pipeline: OccPipeline?
    private var pipelineUnits = ""

    private func current() -> Int { lock.lock(); defer { lock.unlock() }; return generation }

    @discardableResult
    func stop() -> Int { lock.lock(); defer { lock.unlock() }; generation += 1; return generation }

    /// Drop the loaded model (when the tab is left).
    func release() { stop(); queue.async { [self] in pipeline = nil } }

    func start(source: FrameSource, settings: LiveSettings, ready: @escaping @Sendable () -> Void,
               result: @escaping @Sendable (LiveResult) -> Void, failure: @escaping @Sendable (String) -> Void) {
        let mine = stop()
        nonisolated(unsafe) let source = source
        queue.async { [self] in
            guard mine == current() else { return }
            do {
                if pipeline == nil || pipelineUnits != settings.unitKey {
                    pipeline = nil
                    let library = try SharedMetal.library.get()
                    let units = computeUnitChoices.first { $0.key == settings.unitKey }?.units ?? .cpuOnly
                    pipeline = try OccPipeline(assets: Bundle.main.resourceURL!, units: units, library: library) { name in
                        guard let u = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
                            throw OccError.message("\(name).mlmodelc missing from the app")
                        }
                        return u
                    }
                    pipelineUnits = settings.unitKey
                }
                guard let pipeline else { return }
                pipeline.variant = settings.fast ? .fast : .full
                try source.start()
                defer { source.stop() }
                ready()
                while mine == current() {
                    try autoreleasepool {
                        guard let item = try source.next() else { usleep(2000); return }
                        let out = try pipeline.run(item.input)
                        let voxels = pipeline.voxels
                        result(LiveResult(index: item.index, frame: item.picture(), top: topPicture(argmax: out.argmax, voxels: voxels),
                                          voxels: voxelInstances(argmax: out.argmax, voxels: voxels), decodeMs: item.decodeMs,
                                          modelMs: out.total, captured: item.captured, finished: CACurrentMediaTime(),
                                          camera: item.camera))
                    }
                }
            } catch {
                failure("\(error)")
            }
        }
    }
}
