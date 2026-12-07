"""Unit tests of the replacements for the CUDA ops (no checkpoint or dumps needed).
Run: .venv/bin/python -m pytest tests -q   (from phone)"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gwphone import ops  # noqa: E402


def _dense_conv(coords, feats, weight, bias, shape):
    """Reference for the no-duplicate case: scatter into a zero grid, ordinary Conv3d, gather at the active sites."""
    cin = feats.shape[1]
    grid = torch.zeros(cin, *shape, dtype=feats.dtype)
    x, y, z = coords.long().unbind(1)
    grid[:, x, y, z] = feats.T
    w = weight.permute(0, 4, 1, 2, 3)                      # (out,k,k,k,in) -> (out,in,k,k,k)
    out = F.conv3d(grid[None], w, bias, padding=weight.shape[1] // 2)[0]
    return out[:, x, y, z].T


def test_subm_conv_equals_dense_conv_without_duplicates():
    torch.manual_seed(0)
    shape = (12, 11, 6)
    lin = torch.randperm(12 * 11 * 6)[:150]
    coords = torch.stack([lin // 66, (lin // 6) % 11, lin % 6], 1).int()
    f = torch.randn(150, 5, dtype=torch.float64)
    w = torch.randn(7, 5, 5, 5, 5, dtype=torch.float64)
    b = torch.randn(7, dtype=torch.float64)
    h = ops.VoxelHash(coords, spatial_shape=shape)
    assert torch.allclose(ops.subm_conv3d(f, w, b, h), _dense_conv(coords, f, w, b, shape), atol=1e-10)


def test_subm_conv_duplicate_voxels_match_spconv_2_3_6_probe():
    """The exact outputs spconv 2.3.6 produced on CUDA for three rows in voxel A=(5,5,5) and two in B=(6,5,5)
    (winner at B = row 3), with a one-hot weight at kernel position (i,j,k)."""
    coords = torch.tensor([[5, 5, 5]] * 3 + [[6, 5, 5]] * 2, dtype=torch.int32)
    f = torch.tensor([[1.0], [2.0], [4.0], [100.0], [200.0]])
    winner = torch.tensor([0, 0, 0, 3, 3])
    h = ops.VoxelHash(coords, winner=winner)
    expect = {(2, 2, 2): [1, 2, 4, 100, 200],            # centre: every row sees itself
              (3, 2, 2): [100, 100, 100, 0, 0],          # later half: all rows read the neighbour's winner
              (1, 2, 2): [0, 0, 0, 7, 0]}                # first half: only the winner receives, summed over duplicates
    for pos, want in expect.items():
        w = torch.zeros(1, 5, 5, 5, 1)
        w[(0, *pos, 0)] = 1.0
        assert ops.subm_conv3d(f, w, None, h).flatten().tolist() == [float(v) for v in want], pos


def test_splat_matches_brute_force():
    torch.manual_seed(1)
    H, W, D = 20, 18, 6
    pc = torch.tensor([-5.0, -4.5, -1.5])
    G = 60
    means = pc + torch.rand(G, 3) * torch.tensor([H, W, D]) * 0.5 * 0.999
    scales = 0.08 + torch.rand(G, 3) * 0.56
    q = torch.randn(G, 4)
    R = ops.rotation_matrix(q)
    cov_inv = R.transpose(-1, -2) @ torch.diag_embed(1 / scales ** 2) @ R
    means = torch.cat([means, torch.tensor([[0.0, 0.0, -1.0]])])
    scales = torch.cat([scales, torch.tensor([[1000.0, 1000.0, 1000.0]])])
    cov_inv = torch.cat([cov_inv, torch.eye(3)[None] * 1e-6])
    opa = torch.rand(G + 1)
    sem = torch.rand(G + 1, 18)
    mask = torch.rand(H, W, D) < 0.6
    ax = [torch.arange(n) * 0.5 + 0.25 + pc[i] for i, n in enumerate((H, W, D))]
    centres = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1)
    xyz = centres[mask]
    index = torch.full((H * W * D,), -1, dtype=torch.long)
    index[mask.flatten()] = torch.arange(len(xyz))
    got = ops.splat(xyz, index, means, opa, sem, scales, cov_inv, grid=(H, W, D), pc_min=pc.tolist(), chunk=700)

    mi = ((means - pc) / 0.5).int()
    pi = ((xyz - pc) / 0.5).int()
    r = torch.ceil(scales.max(1)[0] * 5 / 0.5).int()
    cover = ((pi[:, None] - mi[None]).abs() <= r[None, :, None]).all(-1)       # M, G
    d = means[None] - xyz[:, None]
    p = -0.5 * torch.einsum("mgi,gij,mgj->mg", d, cov_inv, d)
    want = (cover * opa * torch.exp(p)) @ sem
    assert torch.allclose(got, want, atol=1e-5)


def test_deformable_aggregation_matches_loop():
    torch.manual_seed(2)
    feats = [torch.randn(8, 6, 9), torch.randn(8, 3, 5)]
    pts = torch.rand(4, 3, 2) * 1.2 - 0.1
    wts = torch.rand(4, 3, 2, 2)
    got = ops.deformable_aggregation(feats, pts, wts)
    want = torch.zeros(4, 3, 8)
    for n in range(4):
        for p in range(3):
            u, v = pts[n, p].tolist()
            if not (0 < u < 1 and 0 < v < 1):
                continue
            for l, f in enumerate(feats):
                C, h, w = f.shape
                x, y = u * w - 0.5, v * h - 0.5
                x0, y0 = int(x // 1), int(y // 1)
                for yy, wy in ((y0, 1 - (y - y0)), (y0 + 1, y - y0)):
                    for xx, wx in ((x0, 1 - (x - x0)), (x0 + 1, x - x0)):
                        if 0 <= yy < h and 0 <= xx < w:
                            want[n, p] += wy * wx * f[:, yy, xx] * wts[n, p, l].repeat_interleave(4)
    assert torch.allclose(got, want, atol=1e-5)
