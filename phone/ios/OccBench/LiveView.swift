// Camera, Vietnam and Clips tabs: the frame, the model's latest output in 3-D (or from above), its true speed and lag.
// Launch arguments: --dashcam <file name without .mp4> [--at seconds] (opens Vietnam)
// --scene scene-0103 (opens Clips)  --live-units cpu|ane|gpu|all  --full-model  --every-frame
import AVFoundation
import QuartzCore
import SwiftUI
import UIKit

enum LiveKind { case camera, clips, dashcam }

/// Speed and sensor numbers (never images) to the console and to Documents/occlive.log, newest run only.
enum LiveLog {
    private static let queue = DispatchQueue(label: "occbench.log")
    private static let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("occlive.log")
    private static let handle: FileHandle? = {
        FileManager.default.createFile(atPath: url.path, contents: nil)
        return try? FileHandle(forWritingTo: url)
    }()

    static func write(_ line: String) {
        print(line)
        fflush(stdout)
        queue.async { try? handle?.write(contentsOf: Data((ISO8601DateFormatter().string(from: Date()) + " " + line + "\n").utf8)) }
    }
}

@MainActor
final class LiveModel: ObservableObject {
    let kind: LiveKind
    let clips: [Clip]
    @Published var settings = LiveSettings()
    @Published var paused = false
    @Published var cameraHeight = 1.5 { didSet { height.value = cameraHeight } }
    @Published var show3D = true
    @Published var orbit = Orbit.home
    @Published var picture: UIImage?
    @Published var top: UIImage?
    @Published var voxels: [SIMD4<Float>] = []
    @Published var camera: CameraState?
    @Published var fps = 0.0
    @Published var latencyMs = 0.0
    @Published var delayMs = 0.0
    @Published var status = ""
    // Vietnam tab
    let videos: [DashcamVideo]
    let player = AVPlayer()
    @Published var assumptions = DashcamAssumptions() { didSet { assumed.value = assumptions } }
    @Published var position = 0.0
    @Published var duration = 1.0
    var scrubbing = false
    private let assumed = Shared(DashcamAssumptions())
    private var output: AVPlayerItemVideoOutput?
    private var loaded = ""
    private var startAt = 0.0
    private var timeObserver: Any?
    private var endObserver: NSObjectProtocol?

    private let engine = LiveEngine()
    private let clock = Shared<Double?>(nil)
    private let height = Shared(1.5)
    private var display: Task<Void, Never>?
    private var starting: Task<Void, Never>?
    private var run = 0
    private var finished: [Double] = []
    private var lastLog = 0.0

    init(kind: LiveKind) {
        self.kind = kind
        clips = kind == .clips ? Clip.all() : []
        videos = kind == .dashcam ? DashcamVideo.all() : []
        let args = ProcessInfo.processInfo.arguments
        func value(_ name: String) -> String? {
            guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
            return args[i + 1]
        }
        if let s = value("--scene"), let i = clips.firstIndex(where: { $0.name == s }) { settings.clip = i }
        if let u = value("--live-units") { settings.unitKey = u }
        if args.contains("--full-model") { settings.fast = false }
        if args.contains("--every-frame") { settings.everyFrame = true }
        if kind == .dashcam, let s = value("--dashcam"), let i = videos.firstIndex(where: { $0.file.hasPrefix(s) }) { settings.clip = i }
        if kind == .dashcam, let t = value("--at").flatMap(Double.init) { startAt = t }
    }

    var video: DashcamVideo? { videos.indices.contains(settings.clip) ? videos[settings.clip] : nil }

    /// Load the selected video into the player (keeping the position if it is already there).
    private func prepare(_ video: DashcamVideo) -> AVPlayerItemVideoOutput? {
        if loaded == video.file, let output { return output }
        guard let url = video.url else { return nil }
        let item = AVPlayerItem(url: url)
        let out = AVPlayerItemVideoOutput(pixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferMetalCompatibilityKey as String: true])
        item.add(out)
        player.replaceCurrentItem(with: item)
        player.isMuted = true
        if let old = endObserver { NotificationCenter.default.removeObserver(old) }
        endObserver = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: item,
                                                             queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.player.seek(to: .zero); self?.player.play() }      // loop
        }
        if timeObserver == nil {
            timeObserver = player.addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 4), queue: .main) { [weak self] t in
                MainActor.assumeIsolated {
                    guard let self else { return }
                    if !self.scrubbing { self.position = t.seconds }
                    if let d = self.player.currentItem?.duration.seconds, d.isFinite, d > 0 { self.duration = d }
                }
            }
        }
        assumptions = DashcamAssumptions(hfov: video.hfov, horizon: video.horizon, height: assumptions.height)
        position = startAt
        if startAt > 0 { player.seek(to: CMTime(seconds: startAt, preferredTimescale: 600)); startAt = 0 }
        output = out
        loaded = video.file
        return out
    }

    func seek(to seconds: Double) {
        player.seek(to: CMTime(seconds: seconds, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
    }

    /// Pausing a video only stops the player; the model then has no new frames. Camera and clips stop the model.
    func pauseChanged(active: Bool) {
        if kind == .dashcam { if paused { player.pause() } else if active { player.play() } }
        else if paused { stop() } else if active { restart() }
    }

    var clip: Clip? { clips.indices.contains(settings.clip) ? clips[settings.clip] : nil }

    func restart() {
        stop()
        guard !paused || kind == .dashcam else { return }
        let run = run, settings = settings
        status = "loading the model…"
        fps = 0; finished = []; top = nil; voxels = []; camera = nil
        UIApplication.shared.isIdleTimerDisabled = true
        starting = Task { [weak self] in
            guard let self else { return }
            let source: FrameSource
            if self.kind == .camera {
                guard await CameraSource.authorize() else {
                    self.status = "Camera access is off. Allow it in Settings → OccBench → Camera."
                    return
                }
                source = CameraSource(height: self.height)
            } else if self.kind == .dashcam {
                guard let video = self.video, let output = self.prepare(video) else {
                    self.status = "no Vietnamese videos in this build"
                    return
                }
                source = DashcamSource(output: output, assumptions: self.assumed)
            } else {
                guard let clip = self.clip else { self.status = "no video clips in this build"; return }
                self.picture = clip.url(0).flatMap { UIImage(contentsOfFile: $0.path) }
                source = ClipSource(clip: clip, everyFrame: settings.everyFrame, clockStart: self.clock)
            }
            guard !Task.isCancelled, run == self.run else { return }
            self.engine.start(source: source, settings: settings,
                              ready: { [weak self] in Task { @MainActor in self?.play(run) } },
                              result: { [weak self] r in Task { @MainActor in self?.show(r, run) } },
                              failure: { [weak self] text in
                                  LiveLog.write("OCCLIVE-ERROR \(text)")
                                  Task { @MainActor in self?.status = "error: \(text)" }
                              })
        }
    }

    func stop() {
        run += 1
        starting?.cancel()
        engine.stop()
        clock.value = nil
        display?.cancel()
        player.pause()
        UIApplication.shared.isIdleTimerDisabled = false
    }

    func leave() { stop(); engine.release() }

    private func play(_ run: Int) {
        guard run == self.run else { return }
        status = ""
        if kind == .dashcam && !paused { player.play() }
        guard kind == .clips, let clip else { return }
        clock.value = CACurrentMediaTime()
        display?.cancel()
        guard !settings.everyFrame else { return }          // then the picture advances only when the model does
        display = Task { [weak self] in
            var last = -1
            while !Task.isCancelled {
                if let self, let t0 = self.clock.value {
                    let index = clip.frame(at: CACurrentMediaTime() - t0)
                    if index != last, let url = clip.url(index) {
                        last = index
                        let image = await Task.detached(priority: .userInitiated) {
                            UIImage(contentsOfFile: url.path)?.preparingForDisplay()
                        }.value
                        if !Task.isCancelled { self.picture = image }
                    }
                }
                try? await Task.sleep(nanoseconds: 8_000_000)
            }
        }
    }

    private func show(_ r: LiveResult, _ run: Int) {
        guard run == self.run else { return }
        top = r.top
        voxels = r.voxels
        camera = r.camera
        latencyMs = r.decodeMs + r.modelMs
        delayMs = 1000 * max(r.finished - r.captured, 0)
        if kind == .camera || settings.everyFrame { picture = r.frame }
        finished.append(r.finished)
        finished.removeAll { r.finished - $0 > 3 }
        if let first = finished.first, finished.count > 1 { fps = Double(finished.count - 1) / (r.finished - first) }
        if r.finished - lastLog > 2 {
            lastLog = r.finished
            var line = String(format: "OCCLIVE %@ units=%@ fast=%d fps=%.1f model=%.0fms delay=%.0fms occupied=%d thermal=%@",
                              kind == .camera ? "camera" : (clip?.name ?? video?.file ?? ""), settings.unitKey, settings.fast ? 1 : 0, fps,
                              r.modelMs, delayMs, r.voxels.count, thermalName())
            if let c = r.camera {
                line += String(format: " pitchDown=%.1f roll=%.1f coverage=%.2f focal=%.0f size=%dx%d height=%.2f",
                               c.pitchDown, c.roll, c.coverage, c.focal, c.width, c.height, cameraHeight)
            }
            if kind == .dashcam {
                line += String(format: " t=%.1f hfov=%.0f horizon=%.2f", position, assumptions.hfov, assumptions.horizon)
            }
            LiveLog.write(line)
        }
    }
}

private let legend: [(String, Color)] = [
    ("car", Color(red: 0, green: 150 / 255, blue: 245 / 255)), ("truck", Color(red: 160 / 255, green: 32 / 255, blue: 240 / 255)),
    ("bus", .init(red: 1, green: 1, blue: 0)), ("pedestrian", .init(red: 1, green: 0, blue: 0)),
    ("bike", .init(red: 1, green: 192 / 255, blue: 203 / 255)), ("road", .init(red: 1, green: 0, blue: 1)),
    ("sidewalk", .init(red: 75 / 255, green: 0, blue: 75 / 255)), ("vegetation", .init(red: 0, green: 175 / 255, blue: 0)),
    ("terrain", .init(red: 150 / 255, green: 240 / 255, blue: 80 / 255)),
    ("buildings, poles", .init(red: 230 / 255, green: 230 / 255, blue: 250 / 255)),
]

struct LiveView: View {
    let active: Bool
    @StateObject private var model: LiveModel
    @Environment(\.scenePhase) private var phase

    init(kind: LiveKind, active: Bool) {
        self.active = active
        _model = StateObject(wrappedValue: LiveModel(kind: kind))
    }

    var body: some View {
        GeometryReader { space in
            let wide = space.size.width > space.size.height
            ScrollView {
                VStack(spacing: 8) {
                    let layout = wide ? AnyLayout(HStackLayout(spacing: 6)) : AnyLayout(VStackLayout(spacing: 6))
                    layout {
                        camera
                        output(ratio: wide ? 16.0 / 9.0 : 1.2)
                    }
                    HStack {
                        number(String(format: "%.1f", model.fps), "model FPS")
                        number(String(format: "%.0f ms", model.latencyMs), "per frame")
                        number(String(format: "%.0f ms", model.delayMs), model.kind == .dashcam ? "frame to output" : "behind camera")
                    }
                    if !model.status.isEmpty {
                        HStack {
                            if model.status.hasPrefix("loading") { ProgressView() }
                            Text(model.status).font(.footnote)
                        }
                        .padding(.horizontal)
                    }
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 100), alignment: .leading)], alignment: .leading, spacing: 3) {
                        ForEach(legend, id: \.0) { item in
                            HStack(spacing: 4) {
                                RoundedRectangle(cornerRadius: 2).fill(item.1).frame(width: 10, height: 10)
                                Text(item.0).font(.caption2)
                            }
                        }
                    }
                    .padding(.horizontal)
                    controls
                }
            }
        }
        .onAppear { if active { model.restart() } }
        .onChange(of: active) { _, now in if now { model.restart() } else { model.leave() } }
        .onChange(of: phase) { _, now in if now == .active && active { model.restart() } else if now == .background { model.stop() } }
        .onChange(of: model.settings) { _, _ in if active { model.restart() } }
        .onChange(of: model.paused) { _, _ in model.pauseChanged(active: active) }
    }

    private var hint: String? {
        guard let c = model.camera else { return nil }
        if abs(c.roll) > 50 && abs(c.roll) < 130 { return "Turn the phone sideways" }
        if c.coverage < 0.75 { return "Aim level, at the road ahead" }
        return nil
    }

    @ViewBuilder private var camera: some View {
        if model.kind == .dashcam {
            DashcamPlayer(player: model.player, assumptions: model.assumptions)
                .background(Color(white: 0.12))
                .overlay(alignment: .topLeading) { caption("recorded drive; the model sees the yellow box") }
        } else {
            frame
        }
    }

    private var frame: some View {
        ZStack {
            Color(white: 0.12)
            if let image = model.picture { Image(uiImage: image).resizable() }
            if let hint { Text(hint).font(.headline).padding(8).background(.black.opacity(0.7)).foregroundStyle(.yellow) }
        }
        .aspectRatio(800.0 / 448.0, contentMode: .fit)
        .overlay(alignment: .topLeading) {
            caption(model.kind == .camera ? "your camera, as the model sees it" : "camera, recorded clip")
        }
    }

    private func output(ratio: Double) -> some View {
        ZStack {
            Color(red: 0.07, green: 0.07, blue: 0.09)
            if model.show3D {
                VoxelView(instances: model.voxels, orbit: $model.orbit)
            } else if let top = model.top {
                Image(uiImage: top).interpolation(.none).resizable().aspectRatio(140.0 / 100.0, contentMode: .fit)
                    .overlay(alignment: .bottom) { Image(systemName: "arrowtriangle.up.fill").foregroundStyle(.white) }
            }
        }
        .aspectRatio(ratio, contentMode: .fit)
        .overlay(alignment: .topLeading) { caption(model.show3D ? "model output in 3-D: drag, pinch" : "model output from above") }
        .overlay(alignment: .topTrailing) {
            Button(model.show3D ? "Top" : "3-D") { model.show3D.toggle() }
                .font(.caption.bold()).buttonStyle(.borderedProminent).controlSize(.mini).padding(4)
        }
    }

    private func caption(_ text: String) -> some View {
        Text(text).font(.caption2).padding(4).background(.black.opacity(0.55)).foregroundStyle(.white)
    }

    private func number(_ value: String, _ caption: String) -> some View {
        VStack {
            Text(value).font(.title2.weight(.semibold)).monospacedDigit()
            Text(caption).font(.caption2).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
    }

    private var dashcamControls: some View {
        VStack(spacing: 8) {
            ForEach(Array(model.videos.enumerated()), id: \.offset) { i, v in
                Button { model.settings.clip = i } label: {
                    HStack {
                        Image(systemName: i == model.settings.clip ? "largecircle.fill.circle" : "circle")
                        Text(v.title)
                        Spacer()
                    }
                }
                .buttonStyle(.bordered)
            }
            if let v = model.video { Text(v.description).font(.caption).foregroundStyle(.secondary) }
            HStack {
                Text(clock(model.position)).monospacedDigit()
                Slider(value: $model.position, in: 0...max(model.duration, 1)) { editing in
                    model.scrubbing = editing
                    if !editing { model.seek(to: model.position) }
                }
                Text(clock(model.duration)).monospacedDigit()
            }
            .font(.caption)
            DisclosureGroup("Camera estimates (adjust if the 3-D looks off)") {
                assumption("Horizon, fraction from the top", $model.assumptions.horizon, 0.35...0.85, "%.2f")
                assumption("Horizontal field of view, degrees", $model.assumptions.hfov, 55...120, "%.0f")
                assumption("Camera height, metres", $model.assumptions.height, 0.8...2.2, "%.1f")
            }
            .font(.callout)
        }
    }

    private func assumption(_ name: String, _ value: Binding<Double>, _ range: ClosedRange<Double>, _ format: String) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            Text("\(name): \(String(format: format, value.wrappedValue))").font(.caption)
            Slider(value: value, in: range)
        }
    }

    private func clock(_ s: Double) -> String { String(format: "%d:%02d", Int(s) / 60, Int(s) % 60) }

    private var controls: some View {
        VStack(spacing: 10) {
            if model.kind == .clips {
                Picker("Clip", selection: $model.settings.clip) {
                    ForEach(Array(model.clips.enumerated()), id: \.offset) { i, c in Text(c.name).tag(i) }
                }
                .pickerStyle(.segmented)
                if let clip = model.clip { Text(clip.description).font(.caption).foregroundStyle(.secondary) }
            } else if model.kind == .dashcam {
                dashcamControls
            } else {
                VStack(alignment: .leading, spacing: 2) {
                    Text(String(format: "Camera height above the road: %.1f m", model.cameraHeight)).font(.callout)
                    Slider(value: $model.cameraHeight, in: 0.8...2.2, step: 0.1)
                    if let c = model.camera {
                        Text(String(format: "tilt %.0f° down, roll %.0f°, image covers %.0f %% of the model's view",
                                    c.pitchDown, c.roll, 100 * c.coverage))
                            .font(.caption2).foregroundStyle(.secondary)
                    }
                }
            }
            Button(model.paused ? "Play" : "Pause") { model.paused.toggle() }.buttonStyle(.borderedProminent)
            Toggle("Faster model (3 of 4 passes, slightly less accurate)", isOn: $model.settings.fast)
            if model.kind == .clips {
                Toggle("Show every frame (slow motion instead of real time)", isOn: $model.settings.everyFrame)
            }
            Picker("Core ML units", selection: $model.settings.unitKey) {
                Text("CPU").tag("cpu"); Text("Neural Engine").tag("ane"); Text("GPU").tag("gpu")
            }
            .pickerStyle(.segmented)
            Text(model.kind == .dashcam
                 ? "Vietnamese footage the model never trained on, from cameras nobody calibrated: the output is unverified and there is nothing to score it against."
                 : model.kind == .camera
                 ? "Experimental: trained only on nuScenes dashcam footage (Boston, Singapore), so treat the output as unverified. Never use it to drive. Frames stay on the phone and are not saved."
                 : "nuScenes clips the model never trained on (non-commercial licence). One frame at a time: no memory between frames.")
                .font(.caption2).foregroundStyle(.secondary)
        }
        .padding()
    }
}
