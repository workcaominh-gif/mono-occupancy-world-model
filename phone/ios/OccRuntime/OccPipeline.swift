// The whole single-frame model on device: Core ML (backbone and MLPs) + Metal (sampling, sparse conv, splat) + CPU
// (fp32 anchor maths and neighbour lists). One frame at a time, stages run one after another and are timed separately.
import CoreML
import CoreVideo
import Foundation
import Metal
import simd

/// One camera image with its calibration. `proj` / `projDouble`: row-major 4x4, lidar -> network-input pixels.
protocol PipelineInput {
    var proj: [Float] { get }
    var projDouble: [Double] { get }
    /// Write the 800x448 BGRA network image.
    func fill(_ pixelBuffer: CVPixelBuffer)
}

struct OccFrame: PipelineInput {
    let name: String
    let raw: Data                  // 450 x 800 x 3 BGR
    let proj: [Float]              // 4x4 row major, lidar -> input pixels
    let projDouble: [Double]
    let reference: [UInt8]         // fp32 PyTorch replica, per wedge voxel
    let cuda: [UInt8]              // CUDA model fp32
    let label: [UInt8]

    init(url: URL) throws {
        let d = try Data(contentsOf: url)
        var at = 0
        func take(_ n: Int) -> Data { defer { at += n }; return d.subdata(in: (d.startIndex + at)..<(d.startIndex + at + n)) }
        name = url.deletingPathExtension().lastPathComponent
        raw = take(450 * 800 * 3)
        proj = take(64).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        projDouble = take(128).withUnsafeBytes { Array($0.bindMemory(to: Double.self)) }
        let m = Int(take(4).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) })
        reference = [UInt8](take(m))
        cuda = [UInt8](take(m))
        label = [UInt8](take(m))
    }

    func fill(_ pixelBuffer: CVPixelBuffer) {
        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
        let base = CVPixelBufferGetBaseAddress(pixelBuffer)!.assumingMemoryBound(to: UInt8.self)
        let stride = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let top = 450 - OccGrid.imageH
        self.raw.withUnsafeBytes { bytes in
            let src = bytes.bindMemory(to: UInt8.self).baseAddress!
            for y in 0..<OccGrid.imageH {
                let s = src + (y + top) * OccGrid.imageW * 3
                let d = base + y * stride
                for x in 0..<OccGrid.imageW {
                    d[x * 4] = s[x * 3]; d[x * 4 + 1] = s[x * 3 + 1]; d[x * 4 + 2] = s[x * 3 + 2]; d[x * 4 + 3] = 255
                }
            }
        }
    }
}

struct StageTime { var wall: Double = 0; var gpu: Double = 0 }

/// Names in execution order; `unit` is where the stage runs ("Core ML" stages follow the chosen compute units).
let stageList: [(name: String, unit: String)] = [
    ("image to pixel buffer", "CPU"), ("backbone + FPN", "Core ML"), ("feature layout", "GPU"),
    ("anchor to fp16", "CPU"), ("step A: embed, offsets, weights", "Core ML"),
    ("deformable geometry + sampling", "GPU"), ("step B: projection + FFN", "Core ML"),
    ("sparse neighbour lists", "CPU"), ("sparse conv block", "GPU"), ("step C: refine MLP", "Core ML"),
    ("anchor update fp32", "CPU"), ("Gaussians + tile binning", "CPU"), ("splat + argmax", "GPU"),
]

/// The two cheaper settings that need no retraining (probe_variants.py): stop after 3 of the 4 encoder iterations and
/// splat each Gaussian into a smaller cube (scale multiplier 3 -> radius 4 voxels instead of 7).
struct OccVariant: Equatable {
    var encoderIterations = 4
    var splatMultiplier: Float = 5
    static let full = OccVariant()
    static let fast = OccVariant(encoderIterations: 3, splatMultiplier: 3)
}

final class OccPipeline {
    var variant = OccVariant.full
    let device: MTLDevice
    let units: MLComputeUnits
    private let queue: MTLCommandQueue
    private var pipelines: [String: MTLComputePipelineState] = [:]
    private let weights: MTLBuffer
    private var manifest: [String: Int] = [:]

    private(set) var backbone: CoreMLPart
    private(set) var stepA: [CoreMLPart] = [], stepB: [CoreMLPart] = [], stepC: [CoreMLPart] = []

    private let n = OccGrid.anchors
    private let levels: [(h: Int, w: Int)] = [(56, 100), (28, 50), (14, 25), (7, 13)]
    private var fpn: [SharedTensor] = []
    private var featRows: [MTLBuffer] = []
    private let anchorT, camT, xA, embed, offsets, logits, sampled, xB, xSp, delta: SharedTensor
    private let anchors: MTLBuffer                       // N x 29 fp32
    private let uv, attn, rowsHalf, rowsSum, pairOut, rowStart, rowSlots, slotRow, blockOffset: MTLBuffer
    private let gaussians, semantics, tileStart, tileList: MTLBuffer
    private var sparseBlocks = 0
    private(set) var sparsePairs: [Int] = []
    private var voxelBuffer: MTLBuffer?, argmaxBuffer: MTLBuffer?
    private var voxelKey: [Double] = []
    private(set) var voxelCount = 0
    private(set) var setupMs = 0.0
    private var neighbours = SparseNeighbours()
    private let binner = TileBinner()
    private var pixelBuffer: CVPixelBuffer!
    private let initialAnchor: Data
    private let emptyScalar: Float
    private let slotCapacity = OccGrid.anchors * 32, listCapacity = OccGrid.anchors * 128

    /// `assets` holds Metal/weights.bin + weights.json. `modelURL` returns the compiled .mlmodelc of a graph.
    init(assets: URL, units: MLComputeUnits, library: MTLLibrary, modelURL: (String) throws -> URL) throws {
        device = library.device
        self.units = units
        queue = device.makeCommandQueue()!
        for name in ["features_interleave", "deform_prepare", "deform_sample", "channels_to_rows", "rows_to_channels",
                     "sparse_gemm", "sparse_reduce", "layer_norm_relu", "linear_rows", "splat"] {
            guard let f = library.makeFunction(name: name) else { throw OccError.message("missing kernel \(name)") }
            pipelines[name] = try device.makeComputePipelineState(function: f)
        }
        let blob = try Data(contentsOf: assets.appendingPathComponent("Metal/weights.bin"))
        weights = blob.withUnsafeBytes { library.device.makeBuffer(bytes: $0.baseAddress!, length: blob.count, options: .storageModeShared)! }
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: assets.appendingPathComponent("Metal/weights.json")))
        guard let entries = json as? [String: [String: Any]] else { throw OccError.message("bad weights.json") }
        var offsetsByName: [String: Int] = [:]
        for (k, v) in entries { offsetsByName[k] = v["offset"] as? Int }
        manifest = offsetsByName
        initialAnchor = blob.subdata(in: manifest["anchor"]!..<(manifest["anchor"]! + OccGrid.anchors * OccGrid.anchorDim * 4))
        emptyScalar = blob.subdata(in: manifest["empty_scalar"]!..<(manifest["empty_scalar"]! + 4))
            .withUnsafeBytes { $0.loadUnaligned(as: Float.self) }

        func part(_ name: String) throws -> CoreMLPart { try CoreMLPart(name: name, url: try modelURL(name), units: units) }
        backbone = try part("backbone")
        for k in 0..<4 { stepA.append(try part("stepA\(k)")); stepB.append(try part("stepB\(k)")); stepC.append(try part("stepC\(k)")) }

        let N = OccGrid.anchors, d = OccGrid.dim, dev = library.device
        for l in levels {
            fpn.append(try SharedTensor(dev, [1, d, l.h, l.w]))
            featRows.append(dev.makeBuffer(length: l.h * l.w * d * 2, options: .storageModePrivate)!)
        }
        anchorT = try SharedTensor(dev, [1, OccGrid.anchorDim, 1, N]); camT = try SharedTensor(dev, [1, 12])
        xA = try SharedTensor(dev, [1, d, 1, N]); embed = try SharedTensor(dev, [1, d, 1, N])
        offsets = try SharedTensor(dev, [1, 18, 1, N]); logits = try SharedTensor(dev, [1, 208, 1, N])
        sampled = try SharedTensor(dev, [1, d, 1, N]); xB = try SharedTensor(dev, [1, d, 1, N])
        xSp = try SharedTensor(dev, [1, d, 1, N]); delta = try SharedTensor(dev, [1, OccGrid.anchorDim, 1, N])
        func buf(_ bytes: Int, _ o: MTLResourceOptions = .storageModeShared) -> MTLBuffer { dev.makeBuffer(length: bytes, options: o)! }
        anchors = buf(N * OccGrid.anchorDim * 4)
        uv = buf(N * 13 * 8, .storageModePrivate); attn = buf(N * 13 * 16 * 4, .storageModePrivate)
        rowsHalf = buf(N * d * 2, .storageModePrivate); rowsSum = buf(N * d * 4, .storageModePrivate)
        pairOut = buf(slotCapacity * d * 2, .storageModePrivate)
        rowStart = buf((N + 1) * 4); rowSlots = buf(slotCapacity * 4); slotRow = buf(slotCapacity * 4)
        blockOffset = buf(slotCapacity / 8 * 4)
        gaussians = buf((N + 1) * MemoryLayout<GaussianGPU>.stride); semantics = buf((N + 1) * 20 * 4)
        tileStart = buf((binner.count + 1) * 4); tileList = buf(listCapacity * 4)
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
                     kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary
        CVPixelBufferCreate(nil, OccGrid.imageW, OccGrid.imageH, kCVPixelFormatType_32BGRA, attrs, &pixelBuffer)
    }

    var parts: [CoreMLPart] { [backbone] + (0..<4).flatMap { [stepA[$0], stepB[$0], stepC[$0]] } }

    // MARK: helpers
    private func timed(_ stage: String, _ times: inout [String: StageTime], _ body: () throws -> Void) rethrows {
        let t0 = DispatchTime.now().uptimeNanoseconds
        try body()
        times[stage, default: StageTime()].wall += Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
    }

    private func gpu(_ stage: String, _ times: inout [String: StageTime], _ encode: (MTLComputeCommandEncoder) -> Void) throws {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        encode(enc)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { throw OccError.message("\(stage): \(e.localizedDescription)") }
        times[stage, default: StageTime()].wall += Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        times[stage, default: StageTime()].gpu += (cb.gpuEndTime - cb.gpuStartTime) * 1000
    }

    private func dispatch(_ enc: MTLComputeCommandEncoder, _ name: String, _ w: Int, _ h: Int = 1) {
        let p = pipelines[name]!
        enc.setComputePipelineState(p)
        let tw = min(p.threadExecutionWidth, w)
        let th = max(1, min(p.maxTotalThreadsPerThreadgroup / tw, h))
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
    }

    /// Wedge voxel list: depends only on the calibration, so on a car it is computed once.
    private func prepareVoxels(_ p: [Double]) {
        if p == voxelKey { return }
        let t0 = DispatchTime.now().uptimeNanoseconds
        let v = frustumVoxels(p)
        voxelCount = v.count
        voxelBuffer = v.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) }
        argmaxBuffer = device.makeBuffer(length: v.count, options: .storageModeShared)
        voxelKey = p
        setupMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
    }

    // MARK: inference
    func run(_ frame: PipelineInput) throws -> (argmax: [UInt8], times: [String: StageTime], total: Double) {
        prepareVoxels(frame.projDouble)
        sparsePairs.removeAll(keepingCapacity: true)
        var times: [String: StageTime] = [:]
        let start = DispatchTime.now().uptimeNanoseconds
        timed("image to pixel buffer", &times) { frame.fill(pixelBuffer) }
        try timed("backbone + FPN", &times) {
            var out: [String: SharedTensor] = [:]
            for (i, t) in fpn.enumerated() { out["fpn\(i)"] = t }
            try backbone.run(inputs: ["image": MLFeatureValue(pixelBuffer: pixelBuffer)], outputs: out)
        }
        try gpu("feature layout", &times) { e in
            for (i, l) in levels.enumerated() {
                var hw = UInt32(l.h * l.w)
                e.setBuffer(fpn[i].buffer, offset: 0, index: 0); e.setBuffer(featRows[i], offset: 0, index: 1)
                e.setBytes(&hw, length: 4, index: 2)
                dispatch(e, "features_interleave", OccGrid.dim, l.h * l.w)
            }
        }
        initialAnchor.withUnsafeBytes { anchors.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let a = anchors.contents().bindMemory(to: Float.self, capacity: n * OccGrid.anchorDim)
        for i in 0..<12 { camT.pointer[i] = Float16(frame.proj[i]) }
        var camera: [Float] = Array(frame.proj[0..<12]) + [Float(OccGrid.imageW), Float(OccGrid.imageH), 0, 0]
        var levelShapes: [UInt32] = levels.flatMap { [UInt32($0.h), UInt32($0.w)] }
        var count = UInt32(n)

        for k in 0..<variant.encoderIterations {
            timed("anchor to fp16", &times) {
                let p = anchorT.pointer
                for c in 0..<OccGrid.anchorDim { for i in 0..<n { p[c * n + i] = Float16(a[i * OccGrid.anchorDim + c]) } }
            }
            try timed("step A: embed, offsets, weights", &times) {
                var inputs = ["anchor": MLFeatureValue(multiArray: anchorT.array), "cam": MLFeatureValue(multiArray: camT.array)]
                var out = ["embed": embed, "offsets": offsets, "logits": logits]
                if k > 0 { inputs["x_prev"] = MLFeatureValue(multiArray: xSp.array); out["x"] = xA }
                try stepA[k].run(inputs: inputs, outputs: out)
            }
            let x = k == 0 ? embed : xA
            try gpu("deformable geometry + sampling", &times) { e in
                e.setBuffer(anchors, offset: 0, index: 0); e.setBuffer(offsets.buffer, offset: 0, index: 1)
                e.setBuffer(logits.buffer, offset: 0, index: 2); e.setBytes(&camera, length: camera.count * 4, index: 3)
                e.setBuffer(uv, offset: 0, index: 4); e.setBuffer(attn, offset: 0, index: 5)
                e.setBytes(&count, length: 4, index: 6)
                dispatch(e, "deform_prepare", n)
                for i in 0..<4 { e.setBuffer(featRows[i], offset: 0, index: i) }
                e.setBytes(&levelShapes, length: levelShapes.count * 4, index: 4)
                e.setBuffer(uv, offset: 0, index: 5); e.setBuffer(attn, offset: 0, index: 6)
                e.setBuffer(sampled.buffer, offset: 0, index: 7); e.setBytes(&count, length: 4, index: 8)
                dispatch(e, "deform_sample", n, OccGrid.dim / 4)
            }
            try timed("step B: projection + FFN", &times) {
                try stepB[k].run(inputs: ["sampled": MLFeatureValue(multiArray: sampled.array), "x": MLFeatureValue(multiArray: x.array)],
                                 outputs: ["y": xB])
            }
            timed("sparse neighbour lists", &times) {
                func u32(_ b: MTLBuffer) -> UnsafeMutablePointer<UInt32> { b.contents().bindMemory(to: UInt32.self, capacity: b.length / 4) }
                let r = neighbours.build(anchors: a, rowStart: u32(rowStart), rowSlots: u32(rowSlots), slotRow: u32(slotRow),
                                         blockOffset: u32(blockOffset), capacity: slotCapacity)
                sparseBlocks = r.blocks
                sparsePairs.append(r.pairs)
            }
            try gpu("sparse conv block", &times) { e in
                e.setBuffer(xB.buffer, offset: 0, index: 0); e.setBuffer(rowsHalf, offset: 0, index: 1); e.setBytes(&count, length: 4, index: 2)
                dispatch(e, "channels_to_rows", n, OccGrid.dim)
                for c in 0..<3 {
                    e.setComputePipelineState(pipelines["sparse_gemm"]!)
                    e.setBuffer(rowsHalf, offset: 0, index: 0); e.setBuffer(pairOut, offset: 0, index: 1)
                    e.setBuffer(weights, offset: manifest["sp\(k).\(c).weight"]!, index: 2)
                    e.setBuffer(slotRow, offset: 0, index: 3); e.setBuffer(blockOffset, offset: 0, index: 4)
                    e.setThreadgroupMemoryLength(8 * OccGrid.dim * 2, index: 0)
                    e.dispatchThreadgroups(MTLSize(width: sparseBlocks, height: 1, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    e.setBuffer(pairOut, offset: 0, index: 0); e.setBuffer(rowsSum, offset: 0, index: 1)
                    e.setBuffer(weights, offset: manifest["sp\(k).\(c).bias"]!, index: 2)
                    e.setBuffer(rowStart, offset: 0, index: 3); e.setBuffer(rowSlots, offset: 0, index: 4)
                    dispatch(e, "sparse_reduce", n, OccGrid.dim / 4)
                    e.setBuffer(rowsSum, offset: 0, index: 0)
                    e.setBuffer(weights, offset: manifest["sp\(k).\(c).ln_weight"]!, index: 1)
                    e.setBuffer(weights, offset: manifest["sp\(k).\(c).ln_bias"]!, index: 2)
                    e.setBuffer(rowsHalf, offset: 0, index: 3)
                    dispatch(e, "layer_norm_relu", n)
                }
                e.setBuffer(rowsHalf, offset: 0, index: 0); e.setBuffer(rowsSum, offset: 0, index: 1)
                e.setBuffer(weights, offset: manifest["sp\(k).proj_weight"]!, index: 2)
                e.setBuffer(weights, offset: manifest["sp\(k).proj_bias"]!, index: 3)
                dispatch(e, "linear_rows", n, OccGrid.dim / 4)
                e.setBuffer(rowsSum, offset: 0, index: 0); e.setBuffer(xSp.buffer, offset: 0, index: 1); e.setBytes(&count, length: 4, index: 2)
                dispatch(e, "rows_to_channels", n, OccGrid.dim)
            }
            try timed("step C: refine MLP", &times) {
                try stepC[k].run(inputs: ["x": MLFeatureValue(multiArray: xSp.array), "embed": MLFeatureValue(multiArray: embed.array)],
                                 outputs: ["delta": delta])
            }
            timed("anchor update fp32", &times) { refineAnchors(a, delta: delta.pointer) }
        }

        timed("Gaussians + tile binning", &times) {
            let g = gaussians.contents().bindMemory(to: GaussianGPU.self, capacity: n + 1)
            buildGaussians(anchors: a, emptyScalar: emptyScalar, multiplier: variant.splatMultiplier, gaussians: g,
                           semantics: semantics.contents().bindMemory(to: Float.self, capacity: (n + 1) * 20))
            _ = binner.bin(g, start: tileStart.contents().bindMemory(to: UInt32.self, capacity: binner.count + 1),
                           list: tileList.contents().bindMemory(to: UInt32.self, capacity: listCapacity), capacity: listCapacity)
        }
        try gpu("splat + argmax", &times) { e in
            var cfg: [UInt32] = [UInt32(binner.tx), UInt32(binner.ty), UInt32(binner.tz), UInt32(binner.tile), UInt32(n)]
            e.setBuffer(voxelBuffer, offset: 0, index: 0); e.setBuffer(gaussians, offset: 0, index: 1)
            e.setBuffer(semantics, offset: 0, index: 2); e.setBuffer(tileStart, offset: 0, index: 3)
            e.setBuffer(tileList, offset: 0, index: 4); e.setBytes(&cfg, length: cfg.count * 4, index: 5)
            e.setBuffer(argmaxBuffer, offset: 0, index: 6)
            dispatch(e, "splat", voxelCount)
        }
        let total = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let out = Array(UnsafeBufferPointer(start: argmaxBuffer!.contents().bindMemory(to: UInt8.self, capacity: voxelCount),
                                            count: voxelCount))
        return (out, times, total)
    }

    /// Linear voxel ids of the last calibration (for drawing).
    var voxels: [UInt32] {
        guard let b = voxelBuffer else { return [] }
        return Array(UnsafeBufferPointer(start: b.contents().bindMemory(to: UInt32.self, capacity: voxelCount), count: voxelCount))
    }
}
