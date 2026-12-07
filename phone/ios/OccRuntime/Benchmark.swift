// Runs the pipeline repeatedly and summarises latency and agreement with the references.
import CoreML
import Foundation

struct StageSummary: Codable { var name: String; var unit: String; var medianMs: Double; var p90Ms: Double; var gpuMedianMs: Double? }

struct FrameScore: Codable { var frame: String; var voxels: Int; var vsReference: Double; var vsCuda: Double; var mIoU: Double; var cudaMIoU: Double }

struct BenchmarkReport: Codable {
    var machine: String
    var os: String
    var computeUnits: String
    var encoderIterations: Int
    var splatMultiplier: Float
    var iterations: Int
    var loadSeconds: Double
    var calibrationSetupMs: Double
    var totalMedianMs: Double
    var totalP90Ms: Double
    var fps: Double
    var stages: [StageSummary]
    var frames: [FrameScore]
    var placement: [String: [String: Int]]
    var copiedOutputs: Int
    var thermalBefore: String
    var thermalAfter: String
}

func percentile(_ v: [Double], _ p: Double) -> Double {
    guard !v.isEmpty else { return 0 }
    let s = v.sorted()
    return s[min(s.count - 1, Int((p * Double(s.count - 1)).rounded()))]
}

/// mIoU in points over classes 1...16, ignoring label 0 (run_front.evaluate on these voxels only).
func occupancyMIoU(_ pred: [UInt8], _ label: [UInt8]) -> Double {
    var m = [Double](repeating: 0, count: 18 * 18)
    for i in 0..<pred.count where label[i] != 0 { m[Int(pred[i]) * 18 + Int(label[i])] += 1 }
    var sum = 0.0
    for c in 1...16 {
        var row = 0.0, col = 0.0
        for j in 0..<18 { row += m[c * 18 + j]; col += m[j * 18 + c] }
        let tp = m[c * 18 + c]
        sum += tp / max(row + col - tp, 1)
    }
    return 100 * sum / 16
}

func machineName() -> String {
    var info = utsname()
    uname(&info)
    var model = withUnsafeBytes(of: &info.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    if let sim = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] { model = "Simulator \(sim)" }
    return model
}

func thermalName() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
}

let computeUnitChoices: [(key: String, title: String, units: MLComputeUnits)] = [
    ("ane", "CPU + ANE", .cpuAndNeuralEngine), ("all", "All", .all), ("gpu", "CPU + GPU", .cpuAndGPU), ("cpu", "CPU", .cpuOnly),
]

struct Benchmark {
    static func run(pipeline: OccPipeline, unitsName: String, frames: [OccFrame], iterations: Int, warmup: Int,
                    loadSeconds: Double, withPlacement: Bool,
                    progress: (String) -> Void = { _ in },
                    onResult: (OccFrame, [UInt8]) -> Void = { _, _ in }) async throws -> BenchmarkReport {
        let before = thermalName()
        var scores: [FrameScore] = []
        for i in 0..<warmup { progress("warm-up \(i + 1)/\(warmup)"); _ = try pipeline.run(frames[i % frames.count]) }
        for f in frames {
            let r = try pipeline.run(f)
            precondition(r.argmax.count == f.reference.count, "\(f.name): \(r.argmax.count) voxels, reference \(f.reference.count)")
            func agree(_ b: [UInt8]) -> Double { Double(zip(r.argmax, b).filter { $0 == $1 }.count) / Double(b.count) }
            scores.append(FrameScore(frame: f.name, voxels: r.argmax.count, vsReference: agree(f.reference), vsCuda: agree(f.cuda),
                                     mIoU: occupancyMIoU(r.argmax, f.label), cudaMIoU: occupancyMIoU(f.cuda, f.label)))
            onResult(f, r.argmax)
        }
        var totals: [Double] = []
        var wall: [String: [Double]] = [:], gpuT: [String: [Double]] = [:]
        for i in 0..<iterations {
            if i % 5 == 0 { progress("timing \(i + 1)/\(iterations)") }
            let r = try pipeline.run(frames[i % frames.count])
            totals.append(r.total)
            for (k, t) in r.times { wall[k, default: []].append(t.wall); gpuT[k, default: []].append(t.gpu) }
        }
        let stages = stageList.map { s in
            StageSummary(name: s.name, unit: s.unit, medianMs: percentile(wall[s.name] ?? [], 0.5),
                         p90Ms: percentile(wall[s.name] ?? [], 0.9),
                         gpuMedianMs: s.unit == "GPU" ? percentile(gpuT[s.name] ?? [], 0.5) : nil)
        }
        var placement: [String: [String: Int]] = [:]
        if withPlacement {
            progress("reading compute plans")
            for p in pipeline.parts { placement[p.name] = await p.placement(units: pipeline.units) }
        }
        let med = percentile(totals, 0.5)
        return BenchmarkReport(machine: machineName(), os: ProcessInfo.processInfo.operatingSystemVersionString,
                               computeUnits: unitsName, encoderIterations: pipeline.variant.encoderIterations,
                               splatMultiplier: pipeline.variant.splatMultiplier, iterations: iterations, loadSeconds: loadSeconds,
                               calibrationSetupMs: pipeline.setupMs, totalMedianMs: med, totalP90Ms: percentile(totals, 0.9),
                               fps: med > 0 ? 1000 / med : 0, stages: stages, frames: scores, placement: placement,
                               copiedOutputs: pipeline.parts.reduce(0) { $0 + $1.copiedOutputs },
                               thermalBefore: before, thermalAfter: thermalName())
    }
}
