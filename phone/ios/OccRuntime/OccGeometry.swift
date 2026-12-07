// CPU side of the model: the fp32 maths that must not run in fp16 on the Neural Engine, and the bookkeeping for the
// sparse convolution and the splat. Mirrors gwphone/model.py and gwphone/ops.py.
import Foundation
import simd

enum OccGrid {
    static let nx = 200, ny = 200, nz = 16
    static let voxel: Float = 0.5
    static let lo = SIMD3<Float>(-50, -50, -5)
    static let range = SIMD3<Float>(100, 100, 8)
    static let anchors = 3800, anchorDim = 29, dim = 128, classes = 18
    static let imageW = 800, imageH = 448
}

@inline(__always) func safeSigmoid(_ x: Float) -> Float { 1 / (1 + exp(-min(max(x, -9.21), 9.21))) }

@inline(__always) func rotation(_ raw: SIMD4<Float>) -> (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) {
    let q = raw / max(simd_length(raw), 1e-12)
    let (w, x, y, z) = (q.x, q.y, q.z, q.w)
    return (SIMD3(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            SIMD3(2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            SIMD3(2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))
}

/// Linear voxel ids (x*3200 + y*16 + z) whose centres project into the image: front_lib.frustum_mask in fp64.
/// `p` is the row-major 4x4 lidar -> network-input pixel matrix. Depends only on the camera calibration.
func frustumVoxels(_ p: [Double]) -> [UInt32] {
    var out: [UInt32] = []
    out.reserveCapacity(110_000)
    for i in 0..<OccGrid.nx {
        let x = Double(i) * 0.5 + 0.25 - 50
        for j in 0..<OccGrid.ny {
            let y = Double(j) * 0.5 + 0.25 - 50
            for k in 0..<OccGrid.nz {
                let z = Double(k) * 0.5 + 0.25 - 5
                let d = p[8] * x + p[9] * y + p[10] * z + p[11]
                if d <= 1e-5 { continue }
                let u = (p[0] * x + p[1] * y + p[2] * z + p[3]) / d / Double(OccGrid.imageW)
                let v = (p[4] * x + p[5] * y + p[6] * z + p[7]) / d / Double(OccGrid.imageH)
                if u > 0 && u < 1 && v > 0 && v < 1 { out.append(UInt32((i * OccGrid.ny + j) * OccGrid.nz + k)) }
            }
        }
    }
    return out
}

/// Refine.forward after its MLP: anchor (N x 29) updated with the raw network output `delta` ((29, N) channel first).
func refineAnchors(_ a: UnsafeMutablePointer<Float>, delta: UnsafePointer<Float16>) {
    let n = OccGrid.anchors
    let unit = SIMD3<Float>(4, 4, 1)
    for i in 0..<n {
        let r = a + i * OccGrid.anchorDim
        @inline(__always) func o(_ c: Int) -> Float { Float(delta[c * n + i]) }
        for d in 0..<3 {
            let moved = safeSigmoid(r[d]) * OccGrid.range[d] + OccGrid.lo[d] + (2 * safeSigmoid(o(d)) - 1) * unit[d]
            let u = min(max((moved - OccGrid.lo[d]) / OccGrid.range[d], 1 - 0.9999), 0.9999)
            r[d] = log(u / (1 - u))
        }
        for d in 3..<6 { r[d] += o(d) }
        var b = SIMD4<Float>(o(6) + 1e-5, o(7), o(8), o(9))
        b /= max(simd_length(b), 1e-12)
        let q = SIMD4<Float>(r[6], r[7], r[8], r[9])
        let (aw, ax, ay, az) = (q.x, q.y, q.z, q.w)
        let (bw, bx, by, bz) = (b.x, b.y, b.z, b.w)
        var m = SIMD4<Float>(bw * aw - bx * ax - by * ay - bz * az,
                             bw * ax + bx * aw + by * az - bz * ay,
                             bw * ay + by * aw - bx * az + bz * ax,
                             bw * az + bz * aw + bx * ay - by * ax)
        m /= max(simd_length(m), 1e-12)
        r[6] = m.x; r[7] = m.y; r[8] = m.z; r[9] = m.w
        for d in 10..<OccGrid.anchorDim { r[d] += o(d) }
    }
}

/// Neighbour pairs of the submanifold convolution, with spconv's shared-voxel rule and "lowest row wins":
/// centre: itself; offsets after the centre: the winner of the neighbour voxel; offsets before it: only a winner row
/// receives, from every row of the neighbour voxel.
/// Output layout for the two Metal kernels: pairs grouped by kernel offset in blocks of 8 slots (`slotRow`, unused
/// slots = NO_ROW; `blockOffset` = offset of each block), and per output row the list of its slots (CSR).
struct SparseNeighbours {
    private var head = [Int16](repeating: -1, count: OccGrid.nx * OccGrid.ny * OccGrid.nz)   // row ids fit: 3800 anchors
    private var next = [Int32](repeating: -1, count: OccGrid.anchors)
    private var cell = [Int](repeating: 0, count: OccGrid.anchors)
    private var found: [UInt32] = []                       // offset << 16 | source row, grouped by output row

    mutating func build(anchors a: UnsafePointer<Float>, rowStart: UnsafeMutablePointer<UInt32>,
                        rowSlots: UnsafeMutablePointer<UInt32>, slotRow: UnsafeMutablePointer<UInt32>,
                        blockOffset: UnsafeMutablePointer<UInt32>, capacity: Int) -> (blocks: Int, pairs: Int) {
        let n = OccGrid.anchors
        var coords = [SIMD3<Int32>](repeating: .zero, count: n)
        for i in 0..<n {
            let r = a + i * OccGrid.anchorDim
            var c = SIMD3<Int32>.zero
            for d in 0..<3 {
                let xyz = safeSigmoid(r[d]) * OccGrid.range[d] + OccGrid.lo[d]
                c[d] = Int32((xyz - OccGrid.lo[d]) / OccGrid.voxel)
            }
            coords[i] = c
            cell[i] = (Int(c.x) * OccGrid.ny + Int(c.y)) * OccGrid.nz + Int(c.z)
        }
        for i in stride(from: n - 1, through: 0, by: -1) {       // reverse: the chain head ends up the lowest row
            next[i] = Int32(head[cell[i]])
            head[cell[i]] = Int16(i)
        }
        found.removeAll(keepingCapacity: true)
        var perOffset = [Int](repeating: 0, count: 125)
        head.withUnsafeBufferPointer { h in
            for i in 0..<n {
                rowStart[i] = UInt32(found.count)
                let c = coords[i]
                let isWinner = h[cell[i]] == Int16(i)
                // clip the 5x5x5 window to the grid once instead of testing every offset
                let cx = Int(c.x), cy = Int(c.y), cz = Int(c.z)
                for x in max(cx - 2, 0)...min(cx + 2, OccGrid.nx - 1) {
                    let fx = (x - cx + 2) * 25
                    for y in max(cy - 2, 0)...min(cy + 2, OccGrid.ny - 1) {
                        let fy = fx + (y - cy + 2) * 5
                        let base = (x * OccGrid.ny + y) * OccGrid.nz
                        for z in max(cz - 2, 0)...min(cz + 2, OccGrid.nz - 1) {
                            var j = h[base + z]
                            if j < 0 { continue }
                            let f = fy + (z - cz + 2)
                            if f == 62 {
                                found.append(UInt32(62 << 16 | i)); perOffset[62] += 1
                            } else if f > 62 {
                                found.append(UInt32(f << 16) | UInt32(j)); perOffset[f] += 1
                            } else if isWinner {
                                while j >= 0 {
                                    found.append(UInt32(f << 16) | UInt32(j)); perOffset[f] += 1
                                    j = Int16(next[Int(j)])
                                }
                            }
                        }
                    }
                }
            }
        }
        rowStart[n] = UInt32(found.count)
        for i in 0..<n { head[cell[i]] = -1 }
        var nextSlot = [Int](repeating: 0, count: 125)
        var blocks = 0
        for f in 0..<125 {
            nextSlot[f] = blocks * 8
            let b = (perOffset[f] + 7) / 8
            precondition((blocks + b) * 8 <= capacity, "sparse neighbour list overflow")
            for k in 0..<b { blockOffset[blocks + k] = UInt32(f) }
            blocks += b
        }
        for s in 0..<(blocks * 8) { slotRow[s] = UInt32.max }
        for (k, p) in found.enumerated() {
            let f = Int(p >> 16)
            slotRow[nextSlot[f]] = p & 0xffff
            rowSlots[k] = UInt32(nextSlot[f])
            nextSlot[f] += 1
        }
        return (blocks, found.count)
    }
}

/// Same memory layout as `Gaussian` in Shaders.metal.
struct GaussianGPU {
    var meanOpa: SIMD4<Float>
    var covA: SIMD4<Float>
    var covB: SIMD4<Float>
    var centreRadius: SIMD4<Int32>
}

/// Head.gaussians + the integer centre / radius of splat_prepare. Writes N + 1 Gaussians (last = learned "empty").
func buildGaussians(anchors a: UnsafePointer<Float>, emptyScalar: Float, multiplier: Float,
                    gaussians: UnsafeMutablePointer<GaussianGPU>, semantics: UnsafeMutablePointer<Float>) {
    let n = OccGrid.anchors
    func make(_ mean: SIMD3<Float>, _ s: SIMD3<Float>, _ q: SIMD4<Float>, _ opacity: Float) -> GaussianGPU {
        let (r0, r1, r2) = rotation(q)
        let inv = SIMD3<Float>(1 / (s.x * s.x), 1 / (s.y * s.y), 1 / (s.z * s.z))
        // (R^T diag(inv) R)_ij = sum_k R_ki inv_k R_kj
        @inline(__always) func c(_ i: Int, _ j: Int) -> Float {
            r0[i] * inv.x * r0[j] + r1[i] * inv.y * r1[j] + r2[i] * inv.z * r2[j]
        }
        let ci = SIMD3<Int32>(Int32((mean.x - OccGrid.lo.x) / OccGrid.voxel), Int32((mean.y - OccGrid.lo.y) / OccGrid.voxel),
                              Int32((mean.z - OccGrid.lo.z) / OccGrid.voxel))
        let radius = Int32((max(s.x, max(s.y, s.z)) * multiplier / OccGrid.voxel).rounded(.up))
        return GaussianGPU(meanOpa: SIMD4(mean, opacity), covA: SIMD4(c(0, 0), c(1, 1), c(2, 2), c(0, 1)),
                           covB: SIMD4(c(1, 2), c(0, 2), 0, 0), centreRadius: SIMD4(ci.x, ci.y, ci.z, radius))
    }
    for i in 0..<n {
        let r = a + i * OccGrid.anchorDim
        let mean = SIMD3<Float>(safeSigmoid(r[0]), safeSigmoid(r[1]), safeSigmoid(r[2])) * OccGrid.range + OccGrid.lo
        let scale = 0.08 + (0.64 - 0.08) * SIMD3<Float>(safeSigmoid(r[3]), safeSigmoid(r[4]), safeSigmoid(r[5]))
        gaussians[i] = make(mean, scale, SIMD4(r[6], r[7], r[8], r[9]), safeSigmoid(r[10]))
        let s = semantics + i * 20
        for c in 0..<20 { s[c] = 0 }
        for c in 0..<17 { let v = r[11 + c]; s[c] = v > 20 ? v : log1p(exp(v)) }
    }
    gaussians[n] = make(SIMD3(0, 0, -1), SIMD3(1000, 1000, 1000), SIMD4(1, 0, 0, 0), 1)
    let s = semantics + n * 20
    for c in 0..<20 { s[c] = 0 }
    s[17] = emptyScalar
}

/// Bins the Gaussians' cubes into tiles of `tile`^3 voxels; each tile's list is in increasing Gaussian order.
struct TileBinner {
    let tile = 4
    var tx: Int { OccGrid.nx / tile }
    var ty: Int { OccGrid.ny / tile }
    var tz: Int { OccGrid.nz / tile }
    var count: Int { tx * ty * tz }

    func bin(_ g: UnsafePointer<GaussianGPU>, start: UnsafeMutablePointer<UInt32>,
             list: UnsafeMutablePointer<UInt32>, capacity: Int) -> Int {
        let n = OccGrid.anchors
        var lo = [SIMD3<Int32>](repeating: .zero, count: n), hi = lo
        var counts = [Int](repeating: 0, count: count)
        let top = SIMD3<Int32>(Int32(OccGrid.nx - 1), Int32(OccGrid.ny - 1), Int32(OccGrid.nz - 1))
        for i in 0..<n {
            let c = g[i].centreRadius
            let centre = SIMD3<Int32>(c.x, c.y, c.z)
            lo[i] = simd_max(centre &- SIMD3<Int32>(repeating: c.w), .zero) / Int32(tile)
            hi[i] = simd_min(centre &+ SIMD3<Int32>(repeating: c.w), top) / Int32(tile)
            for x in lo[i].x...hi[i].x { for y in lo[i].y...hi[i].y { for z in lo[i].z...hi[i].z {
                counts[(Int(x) * ty + Int(y)) * tz + Int(z)] += 1
            } } }
        }
        var total = 0
        for t in 0..<count { start[t] = UInt32(total); total += counts[t]; counts[t] = Int(start[t]) }
        start[count] = UInt32(total)
        precondition(total <= capacity, "tile list overflow: \(total)")
        for i in 0..<n {
            for x in lo[i].x...hi[i].x { for y in lo[i].y...hi[i].y { for z in lo[i].z...hi[i].z {
                let t = (Int(x) * ty + Int(y)) * tz + Int(z)
                list[counts[t]] = UInt32(i)
                counts[t] += 1
            } } }
        }
        return total
    }
}
