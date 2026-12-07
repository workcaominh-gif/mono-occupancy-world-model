"""Pure-PyTorch replacements for the three CUDA-only pieces of the model.

1. deformable_aggregation  <- model/encoder/gaussian_encoder/ops (DeformableAggregationFunction): grid_sample, same maths.
2. subm_conv3d             <- spconv 2.3.6 SubMConv3d, INCLUDING its behaviour when two rows share a voxel (see below).
3. splat                   <- model/head/localagg (renderCUDA): same cube neighbourhood, same formula, same summation order.
"""
import torch
import torch.nn.functional as F

SIGMOID_MAX = 9.21
LOGIT_MAX = 0.9999


def safe_sigmoid(x):
    return torch.sigmoid(torch.clamp(x, -SIGMOID_MAX, SIGMOID_MAX))


def safe_inverse_sigmoid_range(x, lo, hi):
    x = (x - lo) / (hi - lo)
    x = torch.clamp(x, 1 - LOGIT_MAX, LOGIT_MAX)
    return torch.log(x / (1 - x))


def rotation_matrix(q):
    """Same value as upstream get_rotation_matrix: (L(q) @ R(q)^T)[1:,1:] for the normalised quaternion q = (w,x,y,z)."""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    left = torch.stack([w, -x, -y, -z, x, w, -z, y, y, z, w, -x, z, -y, x, w], -1).unflatten(-1, (4, 4))
    right = torch.stack([w, -x, -y, -z, x, w, z, -y, y, -z, w, x, z, y, -x, w], -1).unflatten(-1, (4, 4))
    return torch.matmul(left, right.transpose(-1, -2))[..., 1:, 1:]


# ------------------------------------------------------------------------------------------------ deformable aggregation
def deformable_aggregation(feats, points, weights):
    """feats: list of L tensors (C,H_l,W_l). points: (N,P,2) normalised (u,v). weights: (N,P,L,G).
    Returns (N,P,C): sum over levels of bilinear samples (zeros outside the map) times the per-group weight; points outside
    (0,1)^2 contribute nothing."""
    N, P, _ = points.shape
    L, G = weights.shape[2], weights.shape[3]
    C = feats[0].shape[0]
    u, v = points[..., 0], points[..., 1]
    inside = (u > 0) & (u < 1) & (v > 0) & (v < 1)
    grid = (points * 2 - 1).reshape(1, N * P, 1, 2)
    grid = torch.nan_to_num(grid, nan=2.0, posinf=2.0, neginf=-2.0).clamp(-2.0, 2.0)  # outside points are zeroed below anyway
    out = 0
    w = (weights * inside[..., None, None]).reshape(N * P, L, G)
    for l, f in enumerate(feats):
        s = F.grid_sample(f[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, :, :, 0]  # C, N*P
        s = s.transpose(0, 1).reshape(N * P, G, C // G)
        out = out + s * w[:, l, :, None]
    return out.reshape(N, P, C)


# ------------------------------------------------------------------------------------------------ submanifold sparse conv
class VoxelHash:
    """Neighbour structure of one SparseConvTensor: shared by all convolutions on the same coordinates.

    spconv 2.3.6 builds a hash voxel -> row, where the LAST writer wins (a GPU race), and for a (2r+1)^3 kernel with centre
    index c it only queries the first half of the offsets, then mirrors each found pair. The effect, per output row i:
      centre            : its own features
      offsets f > c     : the features of the WINNER row of voxel p_i + d_f            (every row i receives)
      offsets f < c     : the SUM of the features of all rows in voxel p_i + d_f      (only if i is its voxel's winner)
    Without duplicate voxels this is an ordinary submanifold convolution. `winner` (N,) gives the winning row of every
    row's voxel; None = the lowest row index (deterministic; what the CUDA run picks most often)."""

    def __init__(self, coords, spatial_shape=(256, 256, 20), kernel=5, winner=None):
        N = coords.shape[0]
        dev = coords.device
        r = kernel // 2
        nx, ny, nz = (int(s) + 2 * r for s in spatial_shape)
        c = coords.long()
        lin = lambda p: ((p[..., 0] + r) * ny + (p[..., 1] + r)) * nz + (p[..., 2] + r)
        keys = lin(c)
        rows = torch.arange(N, device=dev)
        if winner is None:
            low = torch.full((nx * ny * nz,), N, dtype=torch.long, device=dev)
            low.scatter_reduce_(0, keys, rows, reduce="amin", include_self=True)
            winner = low[keys]
        winner = winner.long()
        table = torch.full((nx * ny * nz,), -1, dtype=torch.long, device=dev)
        table[keys] = winner
        ax = torch.arange(-r, r + 1, device=dev)
        offs = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)   # f = i*k*k + j*k + l
        self.nbr = table[lin(c[None] + offs[:, None])]          # (K, N) winner row of the neighbour voxel or -1
        self.winner = winner
        self.is_winner = winner == rows
        self.centre = offs.shape[0] // 2
        self.n_pairs = None


def subm_conv3d(feats, weight, bias, h: VoxelHash):
    """feats (N,Cin), weight (Cout,k,k,k,Cin) as stored by spconv 2.x, bias (Cout,) -> (N,Cout)."""
    W = weight.reshape(weight.shape[0], -1, weight.shape[-1])           # Cout, K, Cin
    c = h.centre
    summed = torch.zeros_like(feats).index_add_(0, h.winner, feats)     # voxel sums, stored at the winner row
    out = feats @ W[:, c].T
    if bias is not None:
        out = out + bias
    for f in range(W.shape[1]):
        if f == c:
            continue
        j = h.nbr[f]
        if f > c:
            i = torch.nonzero(j >= 0, as_tuple=True)[0]
            src = feats
        else:
            i = torch.nonzero((j >= 0) & h.is_winner, as_tuple=True)[0]
            src = summed
        if i.numel() == 0:
            continue
        out.index_add_(0, i, src.index_select(0, j.index_select(0, i)) @ W[:, f].T)
    return out


# ------------------------------------------------------------------------------------------------ Gaussian -> voxel splat
def splat_prepare(means, scales, pc_min, voxel=0.5, scale_multiplier=5.0):
    """Integer centre voxel and cube radius of every Gaussian (fp32 truncation like the C++ wrapper)."""
    means_int = ((means - pc_min) / voxel).to(torch.int32)
    radii = torch.ceil(scales.max(dim=-1)[0] * scale_multiplier / voxel).to(torch.int32)
    return means_int.long(), radii.long()


def splat(query_xyz, query_index, means, opacities, semantics, scales, cov_inv, grid=(200, 200, 16),
          pc_min=(-50.0, -50.0, -5.0), voxel=0.5, scale_multiplier=5.0, chunk=1_500_000):
    """Occupancy logits at the query voxels.

    query_xyz (M,3) voxel centres; query_index (H*W*D,) maps a linear voxel id to its row in query_xyz or -1.
    means (G,3), opacities (G,), semantics (G,C), scales (G,3), cov_inv (G,3,3).
    logits[v] = sum over Gaussians g whose integer cube [centre-r, centre+r]^3 contains voxel v of
                semantics[g] * opacities[g] * exp(-1/2 d^T cov_inv[g] d),   accumulated in increasing g."""
    dev = means.device
    pc = torch.as_tensor(pc_min, dtype=means.dtype, device=dev)
    mi, radii = splat_prepare(means, scales, pc, voxel, scale_multiplier)
    M, C = query_xyz.shape[0], semantics.shape[1]
    out = torch.zeros(M, C, dtype=means.dtype, device=dev)
    H, W, D = grid
    cov6 = cov_inv.reshape(-1, 9)[:, [0, 4, 8, 1, 5, 2]]               # xx yy zz xy yz xz

    def power(g, q):
        d = means[g] - query_xyz[q]
        c = cov6[g]
        x, y, z = d.unbind(-1)
        p = c[..., 0] * x * x + c[..., 1] * y * y + c[..., 2] * z * z
        p = -0.5 * p - (c[..., 3] * x * y + c[..., 4] * y * z + c[..., 5] * x * z)
        return opacities[g] * torch.exp(p)

    big = radii >= max(grid)                                            # the "empty" Gaussian covers the whole grid
    small = torch.nonzero(~big, as_tuple=True)[0]
    side = 2 * radii[small] + 1
    cum = torch.cumsum(side ** 3, 0)
    start = 0
    while start < small.numel():
        base = int(cum[start - 1]) if start else 0
        end = int(torch.searchsorted(cum, base + chunk, right=True))
        end = max(end, start + 1)
        g = small[start:end]
        n = (2 * radii[g] + 1) ** 3
        gid = torch.repeat_interleave(g, n)
        first = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
        local = torch.arange(gid.numel(), device=dev) - first
        r = radii[gid]
        s = 2 * r + 1
        off = torch.stack([local // (s * s) - r, (local // s) % s - r, local % s - r], -1)
        v = mi[gid] + off
        ok = (v[:, 0] >= 0) & (v[:, 0] < H) & (v[:, 1] >= 0) & (v[:, 1] < W) & (v[:, 2] >= 0) & (v[:, 2] < D)
        gid, v = gid[ok], v[ok]
        q = query_index[(v[:, 0] * W + v[:, 1]) * D + v[:, 2]]
        ok = q >= 0
        gid, q = gid[ok], q[ok]
        out.index_add_(0, q, semantics[gid] * power(gid, q)[:, None])
        start = end
    for g in torch.nonzero(big, as_tuple=True)[0].tolist():
        q = torch.arange(M, device=dev)
        out += semantics[g] * power(torch.full((M,), g, device=dev), q)[:, None]
    return out
