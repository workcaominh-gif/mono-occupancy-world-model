import SwiftUI

struct ContentView: View {
    @State private var tab = ContentView.firstTab

    private static var firstTab: Int {
        let args = ProcessInfo.processInfo.arguments
        return args.contains("--autorun") ? 3 : args.contains("--scene") ? 2 : args.contains("--dashcam") ? 1 : 0
    }

    var body: some View {
        TabView(selection: $tab) {
            LiveView(kind: .camera, active: tab == 0).tabItem { Label("Camera", systemImage: "camera") }.tag(0)
            LiveView(kind: .dashcam, active: tab == 1).tabItem { Label("Vietnam", systemImage: "car") }.tag(1)
            LiveView(kind: .clips, active: tab == 2).tabItem { Label("Clips", systemImage: "film") }.tag(2)
            BenchmarkView().tabItem { Label("Benchmark", systemImage: "speedometer") }.tag(3)
        }
    }
}

struct BenchmarkView: View {
    @StateObject private var model = BenchModel()

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Picker("Core ML units", selection: $model.unitKey) {
                        ForEach(computeUnitChoices, id: \.key) { Text($0.title).tag($0.key) }
                    }
                    .pickerStyle(.segmented)
                    Stepper("Timed frames: \(model.iterations)", value: $model.iterations, in: 10...600, step: 10)
                    Toggle("Fast variant (3 encoder iterations, smaller splat)", isOn: $model.fast)
                    HStack {
                        Button("Run") { Task { await model.run([model.unitKey]) } }
                        Spacer()
                        Button("Run all four") { Task { await model.run(computeUnitChoices.map(\.key)) } }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(model.running)
                    HStack(spacing: 8) {
                        if model.running { ProgressView() }
                        Text(model.status).font(.footnote).textSelection(.enabled)
                    }
                }
                if let camera = model.cameraImage, let top = model.topView {
                    Section("Sample frame and predicted occupancy (top view, 70 m x 50 m ahead)") {
                        Image(uiImage: camera).resizable().scaledToFit()
                        Image(uiImage: top).interpolation(.none).resizable().scaledToFit()
                    }
                }
                ForEach(model.reports.reversed(), id: \.key) { ReportSection(report: $0) }
            }
            .navigationTitle("OccBench")
            .navigationBarTitleDisplayMode(.inline)
        }
        .onAppear { model.autorunIfRequested() }
    }
}

extension BenchmarkReport {
    var key: String { "\(computeUnits) \(encoderIterations) \(splatMultiplier)" }
}

struct ReportSection: View {
    let report: BenchmarkReport

    private func placement(_ prefix: String) -> String {
        var total: [String: Int] = [:]
        for (name, counts) in report.placement where name.hasPrefix(prefix) {
            for (device, n) in counts { total[device, default: 0] += n }
        }
        return total.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", ")
    }

    private func row(_ name: String, _ detail: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading) {
                Text(name)
                if !detail.isEmpty { Text(detail).font(.caption2).foregroundStyle(.secondary) }
            }
            Spacer()
            Text(value).monospacedDigit()
        }
        .font(.callout)
    }

    private func detail(_ s: StageSummary) -> String {
        if s.unit == "GPU" { return String(format: "Metal, GPU busy %.1f ms", s.gpuMedianMs ?? 0) }
        if s.unit != "Core ML" { return s.unit }
        let prefix = s.name.hasPrefix("backbone") ? "backbone" : s.name.hasPrefix("step A") ? "stepA"
            : s.name.hasPrefix("step B") ? "stepB" : "stepC"
        let p = placement(prefix)
        return p.isEmpty ? "Core ML" : "Core ML ops on: \(p)"
    }

    var body: some View {
        Section("\(report.computeUnits)\(report.encoderIterations < 4 ? ", fast variant" : "") on \(report.machine)") {
            row("Per frame (median)", String(format: "p90 %.1f ms, %d frames", report.totalP90Ms, report.iterations),
                String(format: "%.1f ms  %.1f FPS", report.totalMedianMs, report.fps))
            ForEach(report.stages, id: \.name) { s in
                row(s.name, detail(s), String(format: "%.2f ms", s.medianMs))
            }
            let n = Double(max(report.frames.count, 1))
            row("Voxels equal to the fp32 reference", "over \(report.frames.count) bundled frames",
                String(format: "%.3f %%", 100 * report.frames.map(\.vsReference).reduce(0, +) / n))
            row("mIoU, mean of single frames",
                String(format: "CUDA model on the same frames: %.2f. Low because classes absent from a frame count as 0.",
                       report.frames.map(\.cudaMIoU).reduce(0, +) / n),
                String(format: "%.2f", report.frames.map(\.mIoU).reduce(0, +) / n))
            row("Model load", String(format: "calibration setup %.1f ms", report.calibrationSetupMs),
                String(format: "%.1f s", report.loadSeconds))
            row("Thermal state", "before → after", "\(report.thermalBefore) → \(report.thermalAfter)")
        }
    }
}
