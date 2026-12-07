"""CPU smoke test for Stage C (no GaussianWorld, no nuScenes needed): synthetic ego trajectory + synthetic Gaussian state + a toy differentiable head.
Proves: target builder shapes/values (ego_pose and can_bus paths), baselines, metrics, forecast == ego-warp at init, gradients reach the dynamics /
path / brake modules, losses go down in a few steps. NOT a test of the real Stage B model or head (those need the GPU box / data)."""
import sys, os, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stagec_lib as S
torch.manual_seed(0); np.random.seed(0)

def pose(x, y, yaw):
    T = np.eye(4); c, s = np.cos(yaw), np.sin(yaw); T[:2, :2] = [[c, -s], [s, c]]; T[0, 3], T[1, 3] = x, y; return T
def traj(n=30, brake_from=12):
    x = y = yaw = 0.0; v = 10.0; P = []; V = []
    for k in range(n):
        P.append(pose(x, y, yaw)); V.append(v); a = -3.0 if k >= brake_from else 0.0
        x += v * 0.5 * np.cos(yaw); y += v * 0.5 * np.sin(yaw); v = max(0.0, v + a * 0.5); yaw += 0.02
    return P, V
P, V = traj(); cb = [np.r_[np.zeros(13), [v, 0, 0], 0, 0] for v in V]
for name, cbus in (("ego_pose", None), ("can_bus", cb)):
    tg = S.build_targets(P, cbus, 1.5); assert tg["source"] == name, tg["source"]
    n = 30 - S.NPLAN - S.WARM; assert len(tg["t"]) == n and tg["plan"][0].shape == (6, 4) and tg["path"][0].shape == (6, 2) and tg["ego"][0].shape == (S.EGO_DIM,)
    assert set(tg["brake_onset"]) == {-1}, "no CAN data -> pedal labels must be ignored (-1), no decel fallback"
    br = np.array(tg["brake_decel"]); tt = np.array(tg["t"])
    print(name, "positions", n, "brake positives at t =", tt[br == 1].tolist(), "min brake_acc %.2f" % min(tg["brake_acc"]))
    assert br[tt <= 8].sum() == 0 and br[tt >= 12].sum() > 0          # no braking until frame 12; windows t+2..t+4 touch it from t >= 8..
# real-pedal labels on a synthetic CAN stream (2 Hz): pedal up until t=7.0 s, pressure 8 from 7.0 to 8.5 s, 0 else; keyframes every 0.5 s from ts0
ts0 = 1_000_000_000_000; ts_us = [ts0 + int(k * 0.5e6) for k in range(30)]; tt_ = ts0 / 1e6 + np.arange(0, 15, 0.5) + 0.01
br_ = np.where((tt_ - ts0 / 1e6 >= 7.0) & (tt_ - ts0 / 1e6 <= 8.5), 8.0, 0.0); ped = dict(t=tt_, brake=br_, sw=np.where(br_ > 0, 2, 1), speed=np.zeros_like(tt_), zt=np.zeros(0), zv=np.zeros(0))
tg = S.build_targets(P, None, 1.5, ped, ts_us); tt = np.array(tg["t"]); on = np.array(tg["brake_onset"]); an_ = np.array(tg["brake_any"])
K = lambda a_, k: int(a_[tt == k][0])
assert [K(on, k) for k in range(11, 15)] == [1, 1, 1, 1] and K(on, 5) == 0 and K(on, 10) == 0 and [K(on, k) for k in (15, 16, 17)] == [-1, -1, -1] and K(on, 18) == 0, on.tolist()
assert [K(an_, k) for k in range(11, 16)] == [1] * 5 and K(an_, 16) == 0 and K(an_, 10) == 0 and sum(tg["brake_strong"]) == 0
print("pedal onset positives at t =", tt[on == 1].tolist(), "pedal already down (masked) at t =", tt[on == -1].tolist())
assert tg["ego"][0].shape == (S.EGO_DIM,) and tg["ego"][tg["t"].index(15)][6] == 8.0 and tg["ego"][tg["t"].index(15)][5] == 1.0      # causal pedal state at t = 7.5 s
assert tg["ego"][tg["t"].index(13)][6] == 0.0                                                                                       # t = 6.5 s: pedal still up (press starts at 7.0 s)
# path of a straight constant-speed segment: CV baseline error ~ only due to the gentle turn
tg = S.build_targets(P, None); j = tg["t"].index(5)
err = np.linalg.norm(np.array(tg["path_cv"][j]) - np.array(tg["path"][j]), axis=-1); print("CV path error m @0.5..3s:", np.round(err, 2)); assert err[-1] < 1.0
r = S.path_l2(np.array(tg["path_cv"]), np.array(tg["path"])); print("path_l2 keys", sorted(r)); assert r["L2@3s"] >= r["L2@1s"]
# metrics
y = np.array([0, 0, 1, 1, 0, 1]); s = np.array([.1, .2, .8, .7, .3, .6]); assert abs(S.auroc(y, s) - 1.0) < 1e-9 and abs(S.average_precision(y, s) - 1.0) < 1e-9
assert abs(S.auroc(y, 1 - s)) < 1e-9
# grid warp: identity and a 5 m forward shift of the ego -> scene slides back 5 m
g = np.full(S.GRID, S.EMPTY, np.uint8); g[100, 150, 8] = 4
assert (S.warp_grid(g, np.eye(4)) == g).all()
w = S.warp_grid(g, np.linalg.inv(pose(0, 5, 0)) @ np.eye(4)); assert w[100, 140, 8] == 4 and (w == 4).sum() == 1
# model
G, C, Df = 300, 29, 128
anc = torch.randn(1, G, C) * 0.5; feat = torch.randn(1, G, Df); sc = S.StageC(anc_dim=C, feat_dim=Df)
ego = torch.tensor(np.array(tg["ego"][j]))[None]; plan = torch.tensor(np.array(tg["plan"][j]))[None]; steps = S.plan_steps(P, 5, "cpu")
a_l = sc.forecast(anc, feat, plan, ego, steps, learned=True); a_w = sc.forecast(anc, feat, plan, ego, steps, learned=False)
assert len(a_l) == 3 and all(torch.allclose(x, y_, atol=1e-5) for x, y_ in zip(a_l, a_w)), "zero-init forecast must equal pure ego-warp"
pp, bl = sc.decide(anc, feat, ego); assert pp.shape == (1, 6, 2) and bl.shape == (1,)
# toy differentiable "head": soft occupancy of 64 random voxels = sum of gaussian blobs; targets = ego-warped truth + a drifting object
vox = torch.rand(64, 3) * 100 - 50
def toy_head(a):
    xyz = S.anchor_xyz(a)[0]; d = ((vox[:, None] - xyz[None]) ** 2).sum(-1); return (torch.sigmoid(a[0, :, 10])[None] * torch.exp(-d / 50.0)).sum(-1)
tgt = [toy_head(x).detach() + 0.5 for x in a_w]
opt = torch.optim.AdamW(sc.parameters(), lr=2e-3); l0 = None
yb = torch.tensor([float(tg["brake_decel"][j])]); ptar = torch.tensor(np.array(tg["path"][j]))[None]
for it in range(40):
    fa = sc.forecast(anc, feat, plan, ego, steps); pp, bl = sc.decide(anc, feat, ego)
    lo = sum(F.mse_loss(toy_head(x), t_) for x, t_ in zip(fa, tgt)) / 3; lp = F.l1_loss(pp, ptar); lb = F.binary_cross_entropy_with_logits(bl, yb)
    tot = lo + 0.1 * lp + 0.5 * lb; opt.zero_grad(); tot.backward(); opt.step(); l0 = l0 or float(tot)
    if it == 0:
        gd = {n: float(q.grad.abs().sum()) for n, q in sc.named_parameters() if q.grad is not None}
        assert gd["path_head.net.2.weight"] > 0 and gd["brake_head.net.2.weight"] > 0 and gd["dyn.out.weight"] > 0 and gd["dyn.film.weight"] >= 0
print("loss %.4f -> %.4f (occ %.4f path %.3f brake %.3f)" % (l0, float(tot), float(lo), float(lp), float(lb))); assert float(tot) < l0
print("SMOKE OK (synthetic tensors only; params %.2fM)" % (sum(q.numel() for q in sc.parameters()) / 1e6))
