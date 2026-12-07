// The phone's back camera as a model input: newest frame + gravity -> re-projected into the training camera on the GPU.
// Frames stay on the phone; nothing is saved or sent.
import AVFoundation
import CoreMotion
import Metal
import QuartzCore
import UIKit

enum SharedMetal {
    static let device = MTLCreateSystemDefaultDevice()
    /// The shader source ships in the bundle and is compiled once at first use.
    static let library: Result<MTLLibrary, Error> = Result {
        guard let device, let url = Bundle.main.url(forResource: "Shaders", withExtension: "metal") else {
            throw OccError.message("no Metal device or shader source")
        }
        return try device.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: nil)
    }
}

/// A value written by the interface and read by the capture / inference threads.
final class Shared<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: T
    init(_ value: T) { stored = value }
    var value: T {
        get { lock.lock(); defer { lock.unlock() }; return stored }
        set { lock.lock(); stored = newValue; lock.unlock() }
    }
}

/// A copy of the BGRA pixel buffer as an image (for the screen).
private func picture(of buffer: CVPixelBuffer) -> UIImage? {
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
    let stride = CVPixelBufferGetBytesPerRow(buffer), h = CVPixelBufferGetHeight(buffer), w = CVPixelBufferGetWidth(buffer)
    guard let provider = CGDataProvider(data: Data(bytes: base, count: stride * h) as CFData),
          let image = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: stride,
                              space: CGColorSpaceCreateDeviceRGB(),
                              bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder32Little.rawValue
                                                       | CGImageAlphaInfo.noneSkipFirst.rawValue),
                              provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    else { return nil }
    return UIImage(cgImage: image)
}

final class CameraInput: PipelineInput {
    let frame: CVPixelBuffer
    let homography: simd_float3x3
    let proj: [Float]
    let projDouble: [Double]
    let warper: CameraWarper
    private(set) var shown: UIImage?

    init(frame: CVPixelBuffer, homography: simd_float3x3, height: Double, warper: CameraWarper) {
        self.frame = frame
        self.homography = homography
        self.warper = warper
        projDouble = VirtualCamera.projection(height: height)
        proj = projDouble.map { Float($0) }
    }

    func fill(_ pixelBuffer: CVPixelBuffer) {
        warper.warp(frame, into: pixelBuffer, homography: homography)
        shown = picture(of: pixelBuffer)             // exactly what the model sees
    }
}

final class CameraSource: NSObject, FrameSource, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let session = AVCaptureSession()
    private let output = AVCaptureVideoDataOutput()
    private let captureQueue = DispatchQueue(label: "occbench.camera", qos: .userInteractive)
    private let motion = CMMotionManager()
    private let gravity = Shared(SIMD3<Float>(-1, 0, 0))        // level, top of the phone to the left
    private let latest = Shared<(CVPixelBuffer, PhoneIntrinsics, Double)?>(nil)
    private let height: Shared<Double>
    private var fallbackFOV: Float = 70
    private var warper: CameraWarper?
    private var count = 0

    init(height: Shared<Double>) { self.height = height }

    static func authorize() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: return true
        case .notDetermined: return await AVCaptureDevice.requestAccess(for: .video)
        default: return false
        }
    }

    func start() throws {
        warper = try CameraWarper(library: try SharedMetal.library.get())
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw OccError.message("this device has no back camera")
        }
        session.beginConfiguration()
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input), session.canAddOutput(output) else { throw OccError.message("cannot configure the camera") }
        session.addInput(input)
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                                kCVPixelBufferMetalCompatibilityKey as String: true]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: captureQueue)
        session.addOutput(output)
        // 4:3 uses the full sensor height: room to take out the phone's pitch without losing the road or the sky
        let wanted = device.formats.filter { f in
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            return d.width * 3 == d.height * 4 && d.width >= 1280 && f.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= 30 }
        }.min { CMVideoFormatDescriptionGetDimensions($0.formatDescription).width < CMVideoFormatDescriptionGetDimensions($1.formatDescription).width }
        try device.lockForConfiguration()
        if let wanted { device.activeFormat = wanted }
        device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
        device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
        device.unlockForConfiguration()
        if let c = output.connection(with: .video) {
            c.preferredVideoStabilizationMode = .off                       // stabilisation would move the optical centre
            if c.isCameraIntrinsicMatrixDeliverySupported { c.isCameraIntrinsicMatrixDeliveryEnabled = true }
        }
        session.commitConfiguration()
        fallbackFOV = device.activeFormat.videoFieldOfView
        if motion.isDeviceMotionAvailable {
            motion.deviceMotionUpdateInterval = 1.0 / 60
            let store = gravity
            motion.startDeviceMotionUpdates(to: OperationQueue()) { data, _ in
                if let g = data?.gravity { store.value = SIMD3(Float(g.x), Float(g.y), Float(g.z)) }
            }
        }
        session.startRunning()
    }

    func stop() {
        session.stopRunning()
        motion.stopDeviceMotionUpdates()
        latest.value = nil
    }

    func captureOutput(_ o: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let buffer = CMSampleBufferGetImageBuffer(sample) else { return }
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        var k: PhoneIntrinsics
        if let data = CMGetAttachment(sample, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data {
            let m = data.withUnsafeBytes { $0.loadUnaligned(as: matrix_float3x3.self) }
            k = PhoneIntrinsics(fx: m.columns.0.x, fy: m.columns.1.y, cx: m.columns.2.x, cy: m.columns.2.y, width: w, height: h)
        } else {
            let f = Float(w) / 2 / tan(fallbackFOV * .pi / 360)
            k = PhoneIntrinsics(fx: f, fy: f, cx: Float(w) / 2, cy: Float(h) / 2, width: w, height: h)
        }
        latest.value = (buffer, k, CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample)))
    }

    func next() throws -> SourceItem? {
        guard let (buffer, k, time) = latest.value, let warper else { return nil }
        latest.value = nil
        let level = Leveling(deviceGravity: gravity.value)
        let input = CameraInput(frame: buffer, homography: level.homography(k), height: height.value, warper: warper)
        count += 1
        let view = CameraState(pitchDown: level.pitchDownDegrees, roll: level.rollDegrees, coverage: level.coverage(k),
                               focal: k.fx, width: k.width, height: k.height)
        return SourceItem(input: input, index: count, captured: time, decodeMs: 0, picture: { input.shown }, camera: view)
    }
}
