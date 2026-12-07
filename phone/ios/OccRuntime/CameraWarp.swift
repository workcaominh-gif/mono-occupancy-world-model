// GPU re-projection of a camera frame into the model's input buffer (kernel warp_camera in Shaders.metal).
import CoreVideo
import Metal
import simd

final class CameraWarper {
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private var cache: CVMetalTextureCache!

    init(library: MTLLibrary) throws {
        guard let f = library.makeFunction(name: "warp_camera"), let q = library.device.makeCommandQueue() else {
            throw OccError.message("camera warp kernel missing")
        }
        queue = q
        pipeline = try library.device.makeComputePipelineState(function: f)
        CVMetalTextureCacheCreate(nil, nil, library.device, nil, &cache)
    }

    private func texture(_ buffer: CVPixelBuffer) -> (CVMetalTexture, MTLTexture)? {
        var wrapped: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(nil, cache, buffer, nil, .bgra8Unorm, CVPixelBufferGetWidth(buffer),
                                                  CVPixelBufferGetHeight(buffer), 0, &wrapped)
        guard let w = wrapped, let t = CVMetalTextureGetTexture(w) else { return nil }
        return (w, t)
    }

    func warp(_ source: CVPixelBuffer, into target: CVPixelBuffer, homography: simd_float3x3) {
        guard let src = texture(source), let dst = texture(target), let commands = queue.makeCommandBuffer(),
              let encoder = commands.makeComputeCommandEncoder() else { return }
        var h = homography
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(src.1, index: 0)
        encoder.setTexture(dst.1, index: 1)
        encoder.setBytes(&h, length: MemoryLayout<simd_float3x3>.stride, index: 0)
        encoder.dispatchThreads(MTLSize(width: CVPixelBufferGetWidth(target), height: CVPixelBufferGetHeight(target), depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        withExtendedLifetime((src.0, dst.0)) {}
    }
}
