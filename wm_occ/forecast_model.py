"""Latent occupancy FORECASTER (OccWorld / DOME style). Spatio-temporal transformer on the VAE latent (C,50,50).
Inputs : 4 history latents (2 s at 2 Hz) warped into the CURRENT (= last history) ego frame, the last latent warped by the TRUE future pose to
         each of the 6 future frames (plan-warp in latent space, = the query/base of every future step), per-frame ego-pose conditioning.
Output : 6 future latents, each in ITS OWN ego frame (the GT occupancy of frame t+k is in frame t+k's lidar grid; paper protocol).
Residual: out_k = base_k + head(tokens_k), head zero-initialised and AdaLN-Zero gates -> at init out == latent plan-warp exactly.
Warping happens in latent space (feature-map grid_sample, 2 m cells) so ONE latent per frame is cached; the occupancy-space plan-warp is
reported separately as a baseline (wm_eval_lib.plan_warp)."""
import math, torch, torch.nn as nn, torch.nn.functional as F
import torch.utils.checkpoint

CELL = 2.0; NG = 50   # latent grid: 50x50 cells of 2 m covering [-50,50]^2 in the lidar frame (x = rows, y = cols)

def rel_T(P, src, dst):
    """P (B,T,4,4) lidar2global. returns T (B,4,4) = inv(P[src]) @ P[dst]: maps DST-frame coords into the SRC frame (pull-warp matrix)."""
    return torch.linalg.solve(P[:, src].double(), P[:, dst].double())

def warp_latent(z, T):
    """pull-warp z (B,C,50,50), given in the SRC frame, to the DST frame. T (B,4,4) double = inv(l2g_src) @ l2g_dst. zeros outside range."""
    B = z.shape[0]; dev = z.device
    ax = (torch.arange(NG, device=dev, dtype=torch.float64) + 0.5) * CELL - 50.0
    gx, gy = torch.meshgrid(ax, ax, indexing="ij")                               # dst cell centres (x rows, y cols)
    xy = torch.stack([gx, gy], -1).reshape(1, -1, 2)
    R = T[:, :2, :2]; t = T[:, :2, 3]
    s = xy @ R.transpose(1, 2) + t[:, None]                                       # (B,N,2) source x,y (z=0 plane)
    grid = torch.stack([s[..., 1], s[..., 0]], -1) / 50.0                         # grid_sample: [...,0] indexes W (=y), [...,1] indexes H (=x)
    grid = grid.reshape(B, NG, NG, 2).to(z.dtype if z.dtype != torch.float16 else torch.float32)
    return F.grid_sample(z.to(grid.dtype), grid, mode="bilinear", padding_mode="zeros", align_corners=False).to(z.dtype)

def pose_feat(P, ref=3):
    """per-frame ego pose relative to the reference (current) frame: (dx,dy,yaw) -> 6 features. P (B,T,4,4)."""
    T = torch.linalg.solve(P[:, ref:ref + 1].double().expand(-1, P.shape[1], -1, -1), P.double())
    dx, dy = T[..., 0, 3], T[..., 1, 3]; yaw = torch.atan2(T[..., 1, 0], T[..., 0, 0])
    return torch.stack([dx / 10, dy / 10, torch.sin(yaw), torch.cos(yaw) - 1, yaw, (dx ** 2 + dy ** 2).sqrt() / 10], -1).float()

class Attn(nn.Module):
    def __init__(s, D, h):
        super().__init__(); s.h = h; s.qkv = nn.Linear(D, 3 * D); s.o = nn.Linear(D, D)
    def forward(s, x):
        B, N, D = x.shape; q, k, v = s.qkv(x).reshape(B, N, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        return s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))

def mod_(x, sh, sc): return x * (1 + sc) + sh

class Block(nn.Module):
    """factorised space / time attention + MLP, AdaLN-Zero conditioned on the per-frame pose+time vector"""
    def __init__(s, D, h, mlp=4):
        super().__init__()
        s.n1 = nn.LayerNorm(D, elementwise_affine=False); s.sa = Attn(D, h); s.n2 = nn.LayerNorm(D, elementwise_affine=False); s.ta = Attn(D, h)
        s.n3 = nn.LayerNorm(D, elementwise_affine=False); s.mlp = nn.Sequential(nn.Linear(D, mlp * D), nn.GELU(), nn.Linear(mlp * D, D))
        s.mod = nn.Linear(D, 9 * D); nn.init.zeros_(s.mod.weight); nn.init.zeros_(s.mod.bias)
    def forward(s, x, c):            # x (B,T,N,D), c (B,T,D)
        B, T, N, D = x.shape
        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3 = [m[:, :, None] for m in s.mod(F.silu(c)).chunk(9, -1)]
        x = x + g1 * s.sa(mod_(s.n1(x), sh1, sc1).reshape(B * T, N, D)).reshape(B, T, N, D)
        h = mod_(s.n2(x), sh2, sc2).permute(0, 2, 1, 3).reshape(B * N, T, D)
        x = x + g2 * s.ta(h).reshape(B, N, T, D).permute(0, 2, 1, 3)
        return x + g3 * s.mlp(mod_(s.n3(x), sh3, sc3))

class Forecaster(nn.Module):
    def __init__(s, C=64, D=384, depth=10, heads=6, hist=4, fut=6, patch=2):
        super().__init__()
        s.C, s.D, s.hist, s.fut, s.p = C, D, hist, fut, patch; T = hist + fut; n = (NG // patch) ** 2; s.n = n
        s.pe = nn.Conv2d(C, D, patch, patch)
        s.pos = nn.Parameter(torch.randn(1, 1, n, D) * 0.02); s.tpos = nn.Parameter(torch.randn(1, T, 1, D) * 0.02)
        s.pose = nn.Sequential(nn.Linear(6, D), nn.SiLU(), nn.Linear(D, D))
        s.blocks = nn.ModuleList([Block(D, heads) for _ in range(depth)])
        s.nf = nn.LayerNorm(D); s.head = nn.Linear(D, patch * patch * C); nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)
        s.use_ckpt = False
    def forward(s, hist_w, base, pf):
        """hist_w (B,4,C,50,50) history in the current frame; base (B,6,C,50,50) last latent plan-warped to each future frame; pf (B,10,6) pose feats.
        returns (B,6,C,50,50) future latents (each in its own frame) = base + residual."""
        B = hist_w.shape[0]; T = s.hist + s.fut; g = NG // s.p
        z = torch.cat([hist_w, base], 1).flatten(0, 1)
        x = s.pe(z).flatten(2).transpose(1, 2).reshape(B, T, s.n, s.D) + s.pos + s.tpos
        c = s.pose(pf.to(x.dtype)) + s.tpos[:, :, 0]
        for b in s.blocks:
            x = torch.utils.checkpoint.checkpoint(b, x, c, use_reentrant=False) if (s.use_ckpt and s.training) else b(x, c)
        h = s.head(s.nf(x[:, s.hist:]))                                              # (B,6,N,p*p*C)
        h = h.reshape(B * s.fut, g, g, s.p, s.p, s.C).permute(0, 5, 1, 3, 2, 4).reshape(B, s.fut, s.C, NG, NG)
        return base + h.to(base.dtype)

def prepare(lat, P, ref=3, fut=6):
    """lat (B,10,C,50,50) normalised latents, P (B,10,4,4). returns hist_w, base, pose feats"""
    hist_w = torch.stack([lat[:, i] if i == ref else warp_latent(lat[:, i], rel_T(P, i, ref)) for i in range(ref + 1)], 1)
    base = torch.stack([warp_latent(lat[:, ref], rel_T(P, ref, ref + k)) for k in range(1, fut + 1)], 1)
    return hist_w, base, pose_feat(P, ref)
