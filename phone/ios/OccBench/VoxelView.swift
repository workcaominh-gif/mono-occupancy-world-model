// The predicted voxels in 3-D, drawn with Metal. Drag to turn, pinch to zoom, double tap to reset.
import MetalKit
import SwiftUI
import simd

/// Occupied voxels (classes 1...16) as (centre x, y, z in metres, class).
func voxelInstances(argmax: [UInt8], voxels: [UInt32]) -> [SIMD4<Float>] {
    guard argmax.count == voxels.count else { return [] }
    var out: [SIMD4<Float>] = []
    out.reserveCapacity(24_000)
    for (q, lin) in voxels.enumerated() {
        let c = argmax[q]
        if c == 0 || c >= 17 { continue }
        let x = Int(lin) / 3200, y = (Int(lin) / 16) % 200, z = Int(lin) % 16
        out.append(SIMD4(Float(x) * 0.5 - 49.75, Float(y) * 0.5 - 49.75, Float(z) * 0.5 - 4.75, Float(c)))
    }
    return out
}

struct Orbit: Equatable {
    var azimuth: Float = 0
    var elevation: Float = 0.55         // radians above the ground plane
    var distance: Float = 40
    static let home = Orbit()
}

private struct VoxelUniforms {
    var viewProj: simd_float4x4
    var size: SIMD4<Float>
}

private func perspective(fovY: Float, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
    let f = 1 / tan(fovY / 2)
    return simd_float4x4(columns: (SIMD4(f / aspect, 0, 0, 0), SIMD4(0, f, 0, 0),
                                   SIMD4(0, 0, far / (near - far), -1), SIMD4(0, 0, near * far / (near - far), 0)))
}

private func lookAt(eye: SIMD3<Float>, target: SIMD3<Float>, up: SIMD3<Float>) -> simd_float4x4 {
    let z = simd_normalize(eye - target), x = simd_normalize(simd_cross(up, z)), y = simd_cross(z, x)
    return simd_float4x4(columns: (SIMD4(x.x, y.x, z.x, 0), SIMD4(x.y, y.y, z.y, 0), SIMD4(x.z, y.z, z.z, 0),
                                   SIMD4(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)))
}

private final class VoxelRenderer: NSObject, MTKViewDelegate {
    var orbit = Orbit.home
    private var pipeline: MTLRenderPipelineState?
    private var depth: MTLDepthStencilState?
    private var queue: MTLCommandQueue?
    private var buffer: MTLBuffer?
    private var count = 0

    func configure(_ view: MTKView) {
        guard case .success(let library) = SharedMetal.library else { return }
        let d = MTLRenderPipelineDescriptor()
        d.vertexFunction = library.makeFunction(name: "voxel_vertex")
        d.fragmentFunction = library.makeFunction(name: "voxel_fragment")
        d.colorAttachments[0].pixelFormat = view.colorPixelFormat
        d.depthAttachmentPixelFormat = view.depthStencilPixelFormat
        d.rasterSampleCount = view.sampleCount
        pipeline = try? library.device.makeRenderPipelineState(descriptor: d)
        let s = MTLDepthStencilDescriptor()
        s.depthCompareFunction = .less
        s.isDepthWriteEnabled = true
        depth = library.device.makeDepthStencilState(descriptor: s)
        queue = library.device.makeCommandQueue()
    }

    func set(_ instances: [SIMD4<Float>]) {
        count = instances.count
        buffer = count == 0 ? nil : instances.withUnsafeBytes {
            SharedMetal.device?.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        }
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) { view.setNeedsDisplay() }

    func draw(in view: MTKView) {
        guard let pipeline, let depth, let descriptor = view.currentRenderPassDescriptor, let drawable = view.currentDrawable,
              let commands = queue?.makeCommandBuffer(),
              let encoder = commands.makeRenderCommandEncoder(descriptor: descriptor) else { return }
        let target = SIMD3<Float>(0, 12, -1)
        let o = orbit
        let eye = target + o.distance * SIMD3(sin(o.azimuth) * cos(o.elevation), -cos(o.azimuth) * cos(o.elevation), sin(o.elevation))
        let aspect = Float(view.drawableSize.width / max(view.drawableSize.height, 1))
        var u = VoxelUniforms(viewProj: perspective(fovY: 0.85, aspect: aspect, near: 0.5, far: 300)
                              * lookAt(eye: eye, target: target, up: SIMD3(0, 0, 1)), size: SIMD4(0.46, 0.46, 0.46, 0))
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depth)
        if let buffer {
            encoder.setVertexBuffer(buffer, offset: 0, index: 0)
            encoder.setVertexBytes(&u, length: MemoryLayout<VoxelUniforms>.stride, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 36, instanceCount: count)
        }
        var car = SIMD4<Float>(0, -0.5, -1.2, 17)             // the ego car on the road (z = -1.84)
        u.size = SIMD4(1.7, 3.6, 1.2, 0)
        encoder.setVertexBytes(&car, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
        encoder.setVertexBytes(&u, length: MemoryLayout<VoxelUniforms>.stride, index: 1)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 36, instanceCount: 1)
        encoder.endEncoding()
        commands.present(drawable)
        commands.commit()
    }
}

private struct VoxelCanvas: UIViewRepresentable {
    var instances: [SIMD4<Float>]
    var orbit: Orbit

    func makeCoordinator() -> VoxelRenderer { VoxelRenderer() }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: SharedMetal.device)
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.sampleCount = 4
        view.clearColor = MTLClearColor(red: 0.07, green: 0.07, blue: 0.09, alpha: 1)
        view.isPaused = true                       // draw only when there is something new: the GPU is busy enough
        view.enableSetNeedsDisplay = true
        context.coordinator.configure(view)
        view.delegate = context.coordinator
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {
        context.coordinator.orbit = orbit
        context.coordinator.set(instances)
        view.setNeedsDisplay()
    }
}

struct VoxelView: View {
    var instances: [SIMD4<Float>]
    @Binding var orbit: Orbit
    @State private var dragStart: Orbit?
    @State private var pinchStart: Orbit?

    var body: some View {
        VoxelCanvas(instances: instances, orbit: orbit)
            .contentShape(Rectangle())
            .highPriorityGesture(DragGesture(minimumDistance: 2)
                .onChanged { g in
                    let start = dragStart ?? orbit
                    dragStart = start
                    orbit.azimuth = start.azimuth - Float(g.translation.width) * 0.008
                    orbit.elevation = min(max(start.elevation + Float(g.translation.height) * 0.006, 0.05), 1.55)
                }
                .onEnded { _ in dragStart = nil })
            .simultaneousGesture(MagnifyGesture()
                .onChanged { g in
                    let start = pinchStart ?? orbit
                    pinchStart = start
                    orbit.distance = min(max(start.distance / Float(g.magnification), 8), 90)
                }
                .onEnded { _ in pinchStart = nil })
            .onTapGesture(count: 2) { orbit = .home }
    }
}
