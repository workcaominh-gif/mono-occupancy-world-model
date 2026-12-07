// Metal kernels for the parts Core ML cannot run well: deformable sampling, spconv replacement, Gaussian splat.
// Must stay equivalent to gwphone/ops.py + model.py.
#include <metal_stdlib>
using namespace metal;

constant constexpr float SIGMOID_MAX = 9.21f;
constant constexpr uint N_PTS = 13, N_LEVELS = 4, N_GROUPS = 4, DIM = 128, BLOCKS = 32;

inline float safe_sigmoid(float x) { return 1.0f / (1.0f + exp(-clamp(x, -SIGMOID_MAX, SIGMOID_MAX))); }

// ------------------------------------------------------------------ feature maps: (C,H,W) fp16 -> (H*W, C) fp16
kernel void features_interleave(device const half *src [[buffer(0)]], device half *dst [[buffer(1)]],
                                constant uint &hw [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x, p = gid.y;
    dst[p * DIM + c] = src[c * hw + p];
}

// ------------------------------------------------------------------ deformable attention, geometry half
struct Camera { float4 row0, row1, row2; float2 imageWH; };

kernel void deform_prepare(device const float *anchors [[buffer(0)]],      // N x 29, fp32
                           device const half *offsets [[buffer(1)]],       // (18, N) channel first
                           device const half *logits [[buffer(2)]],        // (208, N): level*52 + point*4 + group
                           constant Camera &cam [[buffer(3)]],
                           device float2 *uv [[buffer(4)]],                // N x 13
                           device float *weights [[buffer(5)]],            // N x 13 x 4 level x 4 group
                           constant uint &N [[buffer(6)]],
                           uint n [[thread_position_in_grid]]) {
    device const float *a = anchors + n * 29;
    const float3 lo = float3(-50, -50, -5), range = float3(100, 100, 8);
    const float3 fix[7] = { float3(0), float3(0.45f, 0, 0), float3(-0.45f, 0, 0), float3(0, 0.45f, 0),
                            float3(0, -0.45f, 0), float3(0, 0, 0.45f), float3(0, 0, -0.45f) };
    float3 s = 0.08f + (0.64f - 0.08f) * float3(safe_sigmoid(a[3]), safe_sigmoid(a[4]), safe_sigmoid(a[5]));
    float4 q = float4(a[6], a[7], a[8], a[9]);                             // w x y z
    q /= max(length(q), 1e-12f);
    float w = q.x, x = q.y, y = q.z, z = q.w;
    float3 r0 = float3(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y));
    float3 r1 = float3(2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x));
    float3 r2 = float3(2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y));
    float3 centre = float3(safe_sigmoid(a[0]), safe_sigmoid(a[1]), safe_sigmoid(a[2])) * range + lo;
    bool visible[N_PTS];
    bool any_visible = false;
    for (uint p = 0; p < N_PTS; p++) {
        float3 off;
        if (p < 7) off = fix[p];
        else {
            uint c = (p - 7) * 3;
            off = (float3(safe_sigmoid(float(offsets[c * N + n])), safe_sigmoid(float(offsets[(c + 1) * N + n])),
                          safe_sigmoid(float(offsets[(c + 2) * N + n]))) * 2.0f - 1.0f) * 5.0f;
        }
        float3 v = off * s;
        float3 key = r0 * v.x + r1 * v.y + r2 * v.z + centre;              // R^T v + centre
        float4 h = float4(key, 1.0f);
        float depth = dot(cam.row2, h);
        float2 t = float2(dot(cam.row0, h), dot(cam.row1, h)) / max(depth, 1e-5f) / cam.imageWH;
        uv[n * N_PTS + p] = t;
        visible[p] = depth > 1e-5f && t.x > 0 && t.x < 1 && t.y > 0 && t.y < 1;
        any_visible = any_visible || visible[p];
    }
    for (uint g = 0; g < N_GROUPS; g++) {                                  // softmax over (point, level) per group
        float m = -INFINITY;
        if (any_visible) {
            for (uint p = 0; p < N_PTS; p++) if (visible[p])
                for (uint l = 0; l < N_LEVELS; l++) m = max(m, float(logits[(l * 52 + p * 4 + g) * N + n]));
        }
        float sum = 0;
        for (uint p = 0; p < N_PTS; p++) for (uint l = 0; l < N_LEVELS; l++) {
            float e = !any_visible ? 1.0f : (visible[p] ? exp(float(logits[(l * 52 + p * 4 + g) * N + n]) - m) : 0.0f);
            weights[((n * N_PTS + p) * N_LEVELS + l) * N_GROUPS + g] = e;
            sum += e;
        }
        for (uint p = 0; p < N_PTS; p++) for (uint l = 0; l < N_LEVELS; l++)
            weights[((n * N_PTS + p) * N_LEVELS + l) * N_GROUPS + g] /= sum;
    }
}

// ------------------------------------------------------------------ deformable attention, sampling half
struct Level { uint h, w; };

kernel void deform_sample(device const half4 *f0 [[buffer(0)]], device const half4 *f1 [[buffer(1)]],
                          device const half4 *f2 [[buffer(2)]], device const half4 *f3 [[buffer(3)]],
                          constant Level *levels [[buffer(4)]],
                          device const float2 *uv [[buffer(5)]], device const float *weights [[buffer(6)]],
                          device half *out [[buffer(7)]],                 // (128, N) channel first
                          constant uint &N [[buffer(8)]],
                          uint2 gid [[thread_position_in_grid]]) {        // (anchor, block of 4 channels)
    uint n = gid.x, b = gid.y, g = b / (BLOCKS / N_GROUPS);
    float4 acc = 0;
    for (uint p = 0; p < N_PTS; p++) {
        float2 t = uv[n * N_PTS + p];
        if (!(t.x > 0 && t.x < 1 && t.y > 0 && t.y < 1)) continue;
        for (uint l = 0; l < N_LEVELS; l++) {
            device const half4 *f = l == 0 ? f0 : (l == 1 ? f1 : (l == 2 ? f2 : f3));
            int H = levels[l].h, W = levels[l].w;
            float px = t.x * W - 0.5f, py = t.y * H - 0.5f;
            int x0 = int(floor(px)), y0 = int(floor(py));
            float fx = px - x0, fy = py - y0;
            float4 v = 0;
            if (y0 >= 0 && x0 >= 0)         v += (1 - fy) * (1 - fx) * float4(f[(y0 * W + x0) * BLOCKS + b]);
            if (y0 >= 0 && x0 + 1 < W)      v += (1 - fy) * fx * float4(f[(y0 * W + x0 + 1) * BLOCKS + b]);
            if (y0 + 1 < H && x0 >= 0)      v += fy * (1 - fx) * float4(f[((y0 + 1) * W + x0) * BLOCKS + b]);
            if (y0 + 1 < H && x0 + 1 < W)   v += fy * fx * float4(f[((y0 + 1) * W + x0 + 1) * BLOCKS + b]);
            acc += v * weights[((n * N_PTS + p) * N_LEVELS + l) * N_GROUPS + g];
        }
    }
    for (uint c = 0; c < 4; c++) out[(b * 4 + c) * N + n] = half(acc[c]);
}

// ------------------------------------------------------------------ sparse convolution (spconv replacement)
// Feature rows are (N, 128). A "pair" is (kernel offset f, source row j); the pairs are grouped by f and padded to
// blocks of 8, so one threadgroup does an (8 x 128) @ (128 x 128) product with a single weight matrix. A second
// kernel sums each output row's pair results.
constant constexpr uint NO_ROW = 0xffffffff;

kernel void channels_to_rows(device const half *src [[buffer(0)]], device half *dst [[buffer(1)]],
                             constant uint &N [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    dst[gid.x * DIM + gid.y] = src[gid.y * N + gid.x];
}

kernel void rows_to_channels(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                             constant uint &N [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    dst[gid.y * N + gid.x] = half(src[gid.x * DIM + gid.y]);
}

// threadgroup of exactly one SIMD group (32 threads); weights: [125 offsets][128 in][128 out]
kernel void sparse_gemm(device const half *x [[buffer(0)]], device half *y [[buffer(1)]],
                        device const half *weights [[buffer(2)]],
                        device const uint *slotRow [[buffer(3)]], device const uint *blockOffset [[buffer(4)]],
                        threadgroup half *gathered [[threadgroup(0)]],            // 8 x 128
                        uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint r = tid / 4, quarter = tid % 4;
    uint j = slotRow[block * 8 + r];
    for (uint k = 0; k < 32; k++)
        gathered[r * DIM + quarter * 32 + k] = j == NO_ROW ? half(0) : x[j * DIM + quarter * 32 + k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half *w = weights + blockOffset[block] * DIM * DIM;
    for (uint o = 0; o < DIM; o += 8) {
        simdgroup_half8x8 acc = simdgroup_half8x8(0.0h);
        for (uint i = 0; i < DIM; i += 8) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, gathered + i, DIM);
            simdgroup_load(b, w + i * DIM + o, DIM);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        simdgroup_store(acc, y + block * 8 * DIM + o, DIM);
    }
}

// rowSlots (CSR by output row) lists the pair slots that belong to the row
kernel void sparse_reduce(device const half4 *y [[buffer(0)]], device float4 *out [[buffer(1)]],
                          device const float4 *bias [[buffer(2)]],
                          device const uint *rowStart [[buffer(3)]], device const uint *rowSlots [[buffer(4)]],
                          uint2 gid [[thread_position_in_grid]]) {                // (row, block of 4 channels)
    uint i = gid.x, c = gid.y;
    float4 acc = bias[c];
    for (uint k = rowStart[i]; k < rowStart[i + 1]; k++) acc += float4(y[rowSlots[k] * BLOCKS + c]);
    out[i * BLOCKS + c] = acc;
}

kernel void layer_norm_relu(device const float *x [[buffer(0)]], device const float *weight [[buffer(1)]],
                            device const float *bias [[buffer(2)]], device half *out [[buffer(3)]],
                            uint n [[thread_position_in_grid]]) {
    device const float *r = x + n * DIM;
    float mean = 0;
    for (uint c = 0; c < DIM; c++) mean += r[c];
    mean /= DIM;
    float var = 0;
    for (uint c = 0; c < DIM; c++) { float d = r[c] - mean; var += d * d; }
    float inv = rsqrt(var / DIM + 1e-5f);
    for (uint c = 0; c < DIM; c++) out[n * DIM + c] = half(max((r[c] - mean) * inv * weight[c] + bias[c], 0.0f));
}

kernel void linear_rows(device const half4 *x [[buffer(0)]], device float4 *out [[buffer(1)]],
                        device const float4x4 *weights [[buffer(2)]], device const float4 *bias [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, ob = gid.y;
    float4 acc = bias[ob];
    for (uint ib = 0; ib < BLOCKS; ib++) acc += weights[ob * BLOCKS + ib] * float4(x[i * BLOCKS + ib]);
    out[i * BLOCKS + ob] = acc;
}

// ------------------------------------------------------------------ Gaussian -> voxel splat (localagg replacement)
struct Gaussian {
    float4 mean_opa;            // xyz, opacity
    float4 cov_a;               // xx yy zz xy
    float4 cov_b;               // yz xz - -
    int4 centre_radius;         // integer voxel, radius
};

struct SplatConfig { uint tileX, tileY, tileZ, tile, emptyIndex; };

inline float gauss(device const Gaussian &g, float3 p) {
    float3 d = g.mean_opa.xyz - p;
    float power = g.cov_a.x * d.x * d.x + g.cov_a.y * d.y * d.y + g.cov_a.z * d.z * d.z;
    power = -0.5f * power - (g.cov_a.w * d.x * d.y + g.cov_b.x * d.y * d.z + g.cov_b.y * d.x * d.z);
    return g.mean_opa.w * exp(power);
}

kernel void splat(device const uint *voxels [[buffer(0)]],            // linear voxel ids x*3200 + y*16 + z
                  device const Gaussian *gaussians [[buffer(1)]],
                  device const float4 *semantics [[buffer(2)]],       // 5 float4 per Gaussian (18 classes + 2 pad)
                  device const uint *tileStart [[buffer(3)]], device const uint *tileList [[buffer(4)]],
                  constant SplatConfig &cfg [[buffer(5)]],
                  device uchar *argmax [[buffer(6)]],
                  uint q [[thread_position_in_grid]]) {
    uint lin = voxels[q];
    int3 v = int3(lin / 3200, (lin / 16) % 200, lin % 16);
    float3 p = float3(v) * 0.5f + 0.25f + float3(-50, -50, -5);
    uint t = ((v.x / cfg.tile) * cfg.tileY + v.y / cfg.tile) * cfg.tileZ + v.z / cfg.tile;
    float4 acc[5] = { float4(0), float4(0), float4(0), float4(0), float4(0) };
    for (uint k = tileStart[t]; k < tileStart[t + 1]; k++) {
        uint g = tileList[k];
        int4 cr = gaussians[g].centre_radius;
        int3 d = abs(v - cr.xyz);
        if (d.x > cr.w || d.y > cr.w || d.z > cr.w) continue;
        float w = gauss(gaussians[g], p);
        for (uint c = 0; c < 5; c++) acc[c] += semantics[g * 5 + c] * w;
    }
    uint e = cfg.emptyIndex;                                           // the empty Gaussian covers every voxel, added last
    float we = gauss(gaussians[e], p);
    for (uint c = 0; c < 5; c++) acc[c] += semantics[e * 5 + c] * we;
    uint best = 0; float bv = acc[0].x;
    for (uint c = 1; c < 18; c++) { float s = acc[c / 4][c % 4]; if (s > bv) { bv = s; best = c; } }
    argmax[q] = uchar(best);
}

// ------------------------------------------------------------------ live camera -> the model's virtual camera
// h maps an output pixel (u, v, 1) to homogeneous source pixels. Uncovered pixels get the normalisation mean (the
// network sees zeros there).
kernel void warp_camera(texture2d<float, access::sample> src [[texture(0)]], texture2d<float, access::write> dst [[texture(1)]],
                        constant float3x3 &h [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);
    float3 p = h * float3(float(gid.x), float(gid.y), 1.0f);
    float2 q = p.xy / p.z;
    bool inside = p.z > 0 && q.x >= 0 && q.y >= 0 && q.x <= float(src.get_width() - 1) && q.y <= float(src.get_height() - 1);
    // texture reads are (r, g, b, a); the grey is the BGR mean (123.675, 116.28, 103.53) applied to B, G, R
    float4 grey = float4(103.53f / 255.0f, 116.28f / 255.0f, 123.675f / 255.0f, 1.0f);
    dst.write(inside ? float4(src.sample(s, q + 0.5f).rgb, 1.0f) : grey, gid);
}

// ------------------------------------------------------------------ 3-D view of the occupancy
struct VoxelUniforms { float4x4 viewProj; float4 size; };
struct VoxelVertex { float4 position [[position]]; float3 colour; };

constant float3 CLASS_COLOURS[18] = {          // as the legend and the top view; 17 = the ego car
    float3(0.000, 0.000, 0.000), float3(1.000, 0.471, 0.196), float3(1.000, 0.753, 0.796),
    float3(1.000, 1.000, 0.000), float3(0.000, 0.588, 0.961), float3(0.000, 1.000, 1.000),
    float3(0.784, 0.706, 0.000), float3(1.000, 0.000, 0.000), float3(1.000, 0.941, 0.588),
    float3(0.529, 0.235, 0.000), float3(0.627, 0.125, 0.941), float3(1.000, 0.000, 1.000),
    float3(0.545, 0.537, 0.537), float3(0.294, 0.000, 0.294), float3(0.588, 0.941, 0.314),
    float3(0.902, 0.902, 0.980), float3(0.000, 0.686, 0.000), float3(0.784, 0.784, 0.784) };

vertex VoxelVertex voxel_vertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                                device const float4 *instances [[buffer(0)]],        // centre xyz, class
                                constant VoxelUniforms &u [[buffer(1)]]) {
    const float3 corners[8] = { float3(-1, -1, -1), float3(1, -1, -1), float3(1, 1, -1), float3(-1, 1, -1),
                                float3(-1, -1, 1), float3(1, -1, 1), float3(1, 1, 1), float3(-1, 1, 1) };
    const ushort faces[36] = { 0,2,1, 0,3,2,  4,5,6, 4,6,7,  0,1,5, 0,5,4,  1,2,6, 1,6,5,  2,3,7, 2,7,6,  3,0,4, 3,4,7 };
    const float shade[6] = { 0.45f, 1.0f, 0.78f, 0.62f, 0.7f, 0.56f };             // bottom, top, -y, +x, +y, -x
    float4 inst = instances[iid];
    float3 p = inst.xyz + corners[faces[vid]] * u.size.xyz * 0.5f;
    VoxelVertex out;
    out.position = u.viewProj * float4(p, 1.0f);
    out.colour = CLASS_COLOURS[min(uint(inst.w), 17u)] * shade[vid / 6];
    return out;
}

fragment float4 voxel_fragment(VoxelVertex in [[stage_in]]) { return float4(in.colour, 1.0f); }
