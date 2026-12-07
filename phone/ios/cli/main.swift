// Mac command-line runner of the same runtime the iPhone app uses (accuracy checks and a first latency reading).
//   occbench-cli <assets dir> <Shaders.metal> [--units ane|all|gpu|cpu] [--iterations N] [--dump DIR] [--out report.json]
//                [--encoder-iterations 4|3] [--splat-multiplier 5]
import CoreML
import Foundation
import Metal

var args = Array(CommandLine.arguments.dropFirst())
guard args.count >= 2 else { print("usage: occbench-cli <assets> <Shaders.metal> [options]"); exit(2) }
let assets = URL(fileURLWithPath: args.removeFirst())
let shaderPath = args.removeFirst()
var options: [String: String] = [:]
while args.count >= 2 { options[args.removeFirst()] = args.removeFirst() }
let unitKey = options["--units"] ?? "ane"
guard let choice = computeUnitChoices.first(where: { $0.key == unitKey }) else { print("unknown units \(unitKey)"); exit(2) }

do {
    let device = MTLCreateSystemDefaultDevice()!
    let library = try device.makeLibrary(source: try String(contentsOfFile: shaderPath, encoding: .utf8), options: nil)
    let t0 = Date()
    var compiled: [String: URL] = [:]
    let cache = assets.appendingPathComponent("compiled")
    try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
    for name in ["backbone"] + (0..<4).flatMap({ ["stepA\($0)", "stepB\($0)", "stepC\($0)"] }) {
        let target = cache.appendingPathComponent("\(name).mlmodelc")
        if !FileManager.default.fileExists(atPath: target.path) {
            let tmp = try MLModel.compileModel(at: assets.appendingPathComponent("Models/\(name).mlpackage"))
            try FileManager.default.moveItem(at: tmp, to: target)
        }
        compiled[name] = target
    }
    let pipeline = try OccPipeline(assets: assets, units: choice.units, library: library) { compiled[$0]! }
    let load = Date().timeIntervalSince(t0)
    pipeline.variant.encoderIterations = Int(options["--encoder-iterations"] ?? "4")!
    pipeline.variant.splatMultiplier = Float(options["--splat-multiplier"] ?? "5")!
    precondition((3...4).contains(pipeline.variant.encoderIterations), "only 3 or 4 encoder iterations give a usable model")
    struct Entry: Codable { var file: String }
    let index = try JSONDecoder().decode([Entry].self, from: Data(contentsOf: assets.appendingPathComponent("Frames/frames.json")))
    let frames = try index.map { try OccFrame(url: assets.appendingPathComponent("Frames/\($0.file)")) }
    let dump = options["--dump"].map { URL(fileURLWithPath: $0) }
    if let d = dump { try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true) }
    let report = try await Benchmark.run(
        pipeline: pipeline, unitsName: choice.title, frames: frames, iterations: Int(options["--iterations"] ?? "30")!, warmup: 3,
        loadSeconds: load, withPlacement: true,
        progress: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) },
        onResult: { f, argmax in if let d = dump { try? Data(argmax).write(to: d.appendingPathComponent("\(f.name).u8")) } })
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let json = try encoder.encode(report)
    if let out = options["--out"] { try json.write(to: URL(fileURLWithPath: out)) }
    print(String(format: "units %@ | total median %.1f ms p90 %.1f ms (%.2f FPS) | load %.1f s | calib setup %.1f ms",
                 report.computeUnits, report.totalMedianMs, report.totalP90Ms, report.fps, report.loadSeconds, report.calibrationSetupMs))
    for s in report.stages {
        let name = s.name.padding(toLength: 40, withPad: " ", startingAt: 0)
        print("  \(name) \(s.unit.padding(toLength: 8, withPad: " ", startingAt: 0)) " +
              String(format: "%7.2f ms  p90 %7.2f", s.medianMs, s.p90Ms) + (s.gpuMedianMs.map { String(format: "  gpu %.2f", $0) } ?? ""))
    }
    let n = Double(report.frames.count)
    print(String(format: "agreement vs reference mean %.5f min %.5f | vs CUDA mean %.5f | mIoU %.3f (CUDA %.3f) over %d frames",
                 report.frames.map(\.vsReference).reduce(0, +) / n, report.frames.map(\.vsReference).min()!,
                 report.frames.map(\.vsCuda).reduce(0, +) / n, report.frames.map(\.mIoU).reduce(0, +) / n,
                 report.frames.map(\.cudaMIoU).reduce(0, +) / n, report.frames.count))
    print("copied outputs:", report.copiedOutputs, "| placement:", report.placement.mapValues { $0 }.sorted { $0.key < $1.key }
        .map { "\($0.key)=\($0.value)" }.joined(separator: " "))
} catch {
    print("error:", error)
    exit(1)
}
