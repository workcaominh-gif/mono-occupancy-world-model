// Full-length recorded drives from uncalibrated cameras: the video plays in an AVPlayer, the model takes the newest
// frame and re-projects it into the training camera using an assumed field of view and horizon.
import AVFoundation
import QuartzCore
import SwiftUI
import UIKit

struct DashcamVideo: Codable, Identifiable {
    var file: String
    var title: String
    var description: String
    var source: String
    var hfov: Double               // assumed horizontal field of view, degrees
    var horizon: Double            // assumed horizon row, fraction of the frame height
    var id: String { file }

    var url: URL? { Bundle.main.url(forResource: file, withExtension: nil, subdirectory: "Dashcam") }

    static func all() -> [DashcamVideo] {
        guard let u = Bundle.main.url(forResource: "videos", withExtension: "json", subdirectory: "Dashcam"),
              let d = try? Data(contentsOf: u) else { return [] }
        return (try? JSONDecoder().decode([DashcamVideo].self, from: d)) ?? []
    }
}

/// What the interface may change while the video runs.
struct DashcamAssumptions: Equatable {
    var hfov = 90.0
    var horizon = 0.6
    var height = 1.5
}

final class DashcamSource: FrameSource {
    private let output: AVPlayerItemVideoOutput
    private let assumptions: Shared<DashcamAssumptions>
    private var warper: CameraWarper?
    private var count = 0

    init(output: AVPlayerItemVideoOutput, assumptions: Shared<DashcamAssumptions>) {
        self.output = output
        self.assumptions = assumptions
    }

    func start() throws { warper = try CameraWarper(library: try SharedMetal.library.get()) }
    func stop() {}

    func next() throws -> SourceItem? {
        let now = CACurrentMediaTime()
        let time = output.itemTime(forHostTime: now)
        guard let warper, output.hasNewPixelBuffer(forItemTime: time),
              let frame = output.copyPixelBuffer(forItemTime: time, itemTimeForDisplay: nil) else { return nil }
        let a = assumptions.value
        let h = VirtualCamera.homography(width: CVPixelBufferGetWidth(frame), height: CVPixelBufferGetHeight(frame),
                                         hfovDegrees: a.hfov, horizon: a.horizon)
        let input = CameraInput(frame: frame, homography: h, height: a.height, warper: warper)
        count += 1
        return SourceItem(input: input, index: count, captured: now, decodeMs: 0, picture: { nil }, camera: nil)
    }
}

private final class PlayerContainer: UIView {
    override class var layerClass: AnyClass { AVPlayerLayer.self }
    var playerLayer: AVPlayerLayer { layer as! AVPlayerLayer }
}

private struct PlayerLayerView: UIViewRepresentable {
    let player: AVPlayer
    func makeUIView(context: Context) -> PlayerContainer {
        let v = PlayerContainer()
        v.playerLayer.videoGravity = .resizeAspect
        v.playerLayer.player = player
        return v
    }
    func updateUIView(_ v: PlayerContainer, context: Context) { v.playerLayer.player = player }
}

/// The 16:9 video with the part the model looks at outlined.
struct DashcamPlayer: View {
    let player: AVPlayer
    let assumptions: DashcamAssumptions

    var body: some View {
        PlayerLayerView(player: player)
            .aspectRatio(16.0 / 9.0, contentMode: .fit)
            .overlay {
                GeometryReader { space in
                    let h = VirtualCamera.homography(width: 1280, height: 720, hfovDegrees: assumptions.hfov,
                                                     horizon: assumptions.horizon)
                    let a = h * SIMD3<Float>(0, 0, 1), b = h * SIMD3<Float>(800, 448, 1)
                    let sx = space.size.width / 1280, sy = space.size.height / 720
                    Path(CGRect(x: CGFloat(a.x) * sx, y: CGFloat(a.y) * sy,
                                width: CGFloat(b.x - a.x) * sx, height: CGFloat(b.y - a.y) * sy))
                        .stroke(.yellow.opacity(0.8), lineWidth: 1)
                }
            }
            .clipped()
    }
}
