// One Core ML graph whose tensor inputs and outputs live in shared Metal buffers (fp16, contiguous).
import CoreML
import CoreVideo
import Foundation
import Metal

/// A contiguous fp16 tensor visible to both Core ML (MLMultiArray) and Metal (MTLBuffer).
final class SharedTensor {
    let buffer: MTLBuffer
    let array: MLMultiArray
    let shape: [Int]
    var count: Int { shape.reduce(1, *) }
    var pointer: UnsafeMutablePointer<Float16> { buffer.contents().bindMemory(to: Float16.self, capacity: count) }

    init(_ device: MTLDevice, _ shape: [Int]) throws {
        self.shape = shape
        var strides = [Int](repeating: 1, count: shape.count)
        for i in stride(from: shape.count - 2, through: 0, by: -1) { strides[i] = strides[i + 1] * shape[i + 1] }
        guard let b = device.makeBuffer(length: shape.reduce(1, *) * 2, options: .storageModeShared) else {
            throw OccError.message("cannot allocate Metal buffer")
        }
        buffer = b
        array = try MLMultiArray(dataPointer: b.contents(), shape: shape.map { NSNumber(value: $0) }, dataType: .float16,
                                 strides: strides.map { NSNumber(value: $0) }, deallocator: nil)
    }

    /// Copy a Core ML result that did not use our buffer (any strides).
    func copy(from src: MLMultiArray) {
        let dims = shape.count
        let strides = src.strides.map { $0.intValue }
        precondition(src.dataType == .float16 && src.shape.map { $0.intValue } == shape, "unexpected output tensor")
        src.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Float16.self).baseAddress!
            let inner = shape[dims - 1]
            let innerStride = strides[dims - 1]
            var index = [Int](repeating: 0, count: dims - 1)
            let rows = count / inner
            for r in 0..<rows {
                var offset = 0
                for d in 0..<(dims - 1) { offset += index[d] * strides[d] }
                let out = pointer + r * inner
                if innerStride == 1 { out.update(from: p + offset, count: inner) }
                else { for c in 0..<inner { out[c] = p[offset + c * innerStride] } }
                var d = dims - 2
                while d >= 0 {
                    index[d] += 1
                    if index[d] < shape[d] { break }
                    index[d] = 0
                    d -= 1
                }
            }
        }
    }
}

enum OccError: Error { case message(String) }

final class CoreMLPart {
    let name: String
    let url: URL
    let model: MLModel
    private(set) var copiedOutputs = 0

    /// `url` is a compiled .mlmodelc.
    init(name: String, url: URL, units: MLComputeUnits) throws {
        self.name = name
        self.url = url
        let c = MLModelConfiguration()
        c.computeUnits = units
        model = try MLModel(contentsOf: url, configuration: c)
    }

    func run(inputs: [String: MLFeatureValue], outputs: [String: SharedTensor]) throws {
        let provider = try MLDictionaryFeatureProvider(dictionary: inputs)
        let options = MLPredictionOptions()
        options.outputBackings = outputs.mapValues { $0.array }
        let result = try model.prediction(from: provider, options: options)
        for (key, tensor) in outputs {
            guard let a = result.featureValue(for: key)?.multiArrayValue else { throw OccError.message("\(name): no output \(key)") }
            if a !== tensor.array {
                let same = a.withUnsafeBytes { $0.baseAddress == UnsafeRawPointer(tensor.buffer.contents()) }
                if !same { tensor.copy(from: a); copiedOutputs += 1 }
            }
        }
    }

    /// Number of operations this graph would run on each device (iOS 17.4+ / macOS 14.4+).
    func placement(units: MLComputeUnits) async -> [String: Int] {
        guard #available(iOS 17.4, macOS 14.4, *) else { return [:] }
        let c = MLModelConfiguration()
        c.computeUnits = units
        guard let plan = try? await MLComputePlan.load(contentsOf: url, configuration: c),
              case let .program(program) = plan.modelStructure,
              let main = program.functions["main"] else { return [:] }
        var counts: [String: Int] = [:]
        for op in main.block.operations {
            guard let usage = plan.deviceUsage(for: op) else { continue }
            let key: String
            switch usage.preferred {
            case .cpu: key = "CPU"
            case .gpu: key = "GPU"
            case .neuralEngine: key = "ANE"
            @unknown default: key = "other"
            }
            counts[key, default: 0] += 1
        }
        return counts
    }
}
