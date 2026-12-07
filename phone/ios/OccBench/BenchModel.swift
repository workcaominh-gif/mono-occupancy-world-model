import CoreML
import Metal
import SwiftUI
import UIKit

@MainActor
final class BenchModel: ObservableObject {
    @Published var unitKey = "ane"
    @Published var iterations = 50
    @Published var fast = false
    @Published var status = "Ready"
    @Published var running = false
    @Published var reports: [BenchmarkReport] = []
    @Published var cameraImage: UIImage?
    @Published var topView: UIImage?

    static func argument(_ name: String) -> String? {
        let a = ProcessInfo.processInfo.arguments
        guard let i = a.firstIndex(of: name), i + 1 < a.count else { return nil }
        return a[i + 1]
    }

    func autorunIfRequested() {
        guard ProcessInfo.processInfo.arguments.contains("--autorun"), !running else { return }
        if let n = Self.argument("--iterations").flatMap(Int.init) { iterations = n }
        let u = Self.argument("--units") ?? "ane"
        fast = ProcessInfo.processInfo.arguments.contains("--fast")
        Task {
            if u == "sweep" {                       // all four settings, then the fast variant on the Neural Engine
                await run(computeUnitChoices.map(\.key), variants: [false])
                await run(["ane"], variants: [true])
            } else {
                await run([u])
            }
            print("OCCBENCH-DONE")
            fflush(stdout)
        }
    }

    func run(_ keys: [String], variants: [Bool]? = nil) async {
        running = true
        UIApplication.shared.isIdleTimerDisabled = true
        defer { running = false; UIApplication.shared.isIdleTimerDisabled = false }
        for (key, useFast) in (variants ?? [fast]).flatMap({ v in keys.map { ($0, v) } }) {
            guard let choice = computeUnitChoices.first(where: { $0.key == key }) else { status = "unknown units \(key)"; continue }
            unitKey = key
            status = "loading models (\(choice.title)); the first launch compiles them for the Neural Engine"
            do {
                let n = iterations
                let variant: OccVariant = useFast ? .fast : .full
                let show: @Sendable (String) -> Void = { [weak self] text in
                    Task { @MainActor in self?.status = "\(choice.title): \(text)" }
                }
                let (report, image, top) = try await Task.detached(priority: .userInitiated) { () -> (BenchmarkReport, UIImage?, UIImage?) in
                    try await Self.benchmark(choice: choice, variant: variant, iterations: n, progress: show)
                }.value
                reports.removeAll { $0.computeUnits == report.computeUnits && $0.encoderIterations == report.encoderIterations }
                reports.append(report)
                cameraImage = image
                topView = top
                save(report, key: useFast ? "\(key)_fast" : key)
                status = String(format: "%@: %.1f ms per frame (%.1f FPS)", report.computeUnits, report.totalMedianMs, report.fps)
            } catch {
                status = "error: \(error)"
                print("OCCBENCH-ERROR \(error)")
                fflush(stdout)
            }
        }
    }

    private func save(_ report: BenchmarkReport, key: String) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let json = try? encoder.encode(report) else { return }
        print("OCCBENCH-REPORT \(key) \(String(decoding: json, as: UTF8.self))")
        fflush(stdout)
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        try? json.write(to: docs.appendingPathComponent("occbench_\(key).json"))
    }

    nonisolated static func benchmark(choice: (key: String, title: String, units: MLComputeUnits), variant: OccVariant, iterations: Int,
                                      progress: @escaping @Sendable (String) -> Void) async throws -> (BenchmarkReport, UIImage?, UIImage?) {
        guard let device = MTLCreateSystemDefaultDevice(), let root = Bundle.main.resourceURL,
              let shaders = Bundle.main.url(forResource: "Shaders", withExtension: "metal") else {
            throw OccError.message("no Metal device or shader source in the bundle")
        }
        let t0 = Date()
        let library = try await device.makeLibrary(source: String(contentsOf: shaders, encoding: .utf8), options: nil)
        let pipeline = try OccPipeline(assets: root, units: choice.units, library: library) { name in
            guard let u = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
                throw OccError.message("\(name).mlmodelc missing from the app")
            }
            return u
        }
        let load = Date().timeIntervalSince(t0)
        pipeline.variant = variant
        struct Entry: Codable { var file: String }
        let index = try JSONDecoder().decode([Entry].self, from: Data(contentsOf: root.appendingPathComponent("Frames/frames.json")))
        let frames = try index.map { try OccFrame(url: root.appendingPathComponent("Frames/\($0.file)")) }
        var firstOutput: [UInt8] = []
        let report = try await Benchmark.run(
            pipeline: pipeline, unitsName: choice.title, frames: frames, iterations: iterations, warmup: 3,
            loadSeconds: load, withPlacement: true, progress: progress,
            onResult: { f, argmax in if f.name == frames[0].name { firstOutput = argmax } })
        _ = try pipeline.run(frames[0])                       // leaves the first frame's voxel list in place for drawing
        return (report, cameraPicture(frames[0].raw), topPicture(argmax: firstOutput, voxels: pipeline.voxels))
    }
}
