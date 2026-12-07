"""Stage C library: action-conditioned forecasting on top of the Stage B streaming Gaussian state (front camera only).

CAUSALITY (read this first). For a prediction made at keyframe t the networks may read ONLY frames <= t:
  * the streaming Gaussian state (built from images <= t, history carried by Stage B),
  * the ego state at t: velocity / acceleration / yaw rate from poses (or can_bus) of frames <= t.
The ONE exception is the forecast head's *plan* input = the ego's FUTURE poses t+0.5 s ... t+3 s (relative to the pose at t). This is the
"action" a world model is conditioned on (as in OccWorld / Drive-OccWorld). The path head and the brake head do NOT receive the plan:
they read the state + the past-only ego state. Every function below that touches future poses says so (names carry "plan" / "future").

Pure numpy/torch on purpose: no GaussianWorld import at module level, so the target builders, the heads and the metrics are unit-testable
on a laptop. GaussianWorld-dependent pieces (dataset class, streaming driver) import lazily inside their functions.

Frame conventions: nuScenes keyframes are 2 Hz, so 1 s = 2 keyframes. HORIZONS = 1, 2, 3 s -> keyframe offsets (2, 4, 6). All poses are
lidar2global 4x4 (same arithmetic as the dataset's get_data_info). Grid: 200x200x16, 0.5 m, pc range [-50,-50,-5,50,50,3], lidar frame (+y forward).
"""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

DT = 0.5                       # keyframe spacing (s)
HORIZON_S = (1, 2, 3)          # forecast horizons in seconds
HK = tuple(int(h / DT) for h in HORIZON_S)    # (2, 4, 6) keyframe offsets
NPLAN = 6                      # plan / path length: 0.5 s steps up to 3 s
WARM = 3                       # first keyframe index that is scored / trained (needs history + 2 past poses)
GRID = (200, 200, 16); VOX = 0.5; PC_MIN = np.array([-50., -50., -5.], np.float32)
PC_RANGE = (-50., -50., -5., 50., 50., 3.)
EMPTY = 17
SIGMOID_MAX = 9.21; LOGIT_MAX = 0.9999


# ====================================================================== targets (numpy; future poses = plan / labels only)
def yaw_of(T):
    """Heading of a 4x4 pose around z (rad), from its rotation block."""
    return math.atan2(T[1, 0], T[0, 0])

def rel_pose(l2g_ref, l2g_other):
    """Pose of `other` expressed in the ref lidar frame: inv(ref) @ other (4x4)."""
    return np.linalg.inv(l2g_ref) @ l2g_other

def speed_series(l2g, can_bus=None, dt=DT):
    """Ego speed at every keyframe. Returns (speed_causal[T], speed_central[T], source).
    can_bus (list of 18-vectors from the nuScenes can_bus message in the infos; vel = [13:16], BEVFormer layout) if EVERY frame has a
    non-degenerate one, else the ego_pose finite difference. speed_causal[k] uses only frames <= k (backward difference / can_bus speed at k);
    speed_central[k] is the symmetric one used ONLY to build brake labels (future)."""
    T = len(l2g); p = np.stack([m[:3, 3] for m in l2g])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt                     # seg[i] = speed over [i, i+1]
    if can_bus is not None and len(can_bus) == T and all(c is not None and len(c) >= 16 for c in can_bus):
        v = np.array([np.linalg.norm(np.asarray(c, np.float64)[13:16]) for c in can_bus])
        if np.isfinite(v).all() and v.max() > 0.0:
            cen = v.copy(); cen[1:-1] = v[1:-1]                                   # can_bus is an instantaneous speed: central == causal
            return v, cen, "can_bus"
    sc = np.concatenate([[seg[0]], seg])                                         # sc[k] = |p_k - p_{k-1}|/dt (backward)
    cen = np.empty(T); cen[1:-1] = 0.5 * (seg[:-1] + seg[1:]); cen[0] = seg[0]; cen[-1] = seg[-1]
    return sc, cen, "ego_pose"

EGO_DIM = 7                    # vx, vy, speed, accel now, yaw rate, pedal pressed now, pedal pressure now
def ego_state(l2g, sp_causal, t, pedal=(0.0, 0.0)):
    """PAST-ONLY ego state at keyframe t (needs t >= 2): [vx, vy] (m/s, in the lidar frame at t, backward difference), speed, longitudinal
    acceleration now (m/s^2, backward difference of causal speed), yaw rate (rad/s, backward), pedal pressed now (0/1), pedal pressure now
    (0..126 raw units). Uses poses/speeds/pedal samples of frames <= t only (pedal = pedal_now(), causal). Scenes without CAN data: pedal = (0, 0)."""
    d = rel_pose(l2g[t], l2g[t - 1])                                          # pose of t-1 in frame t
    v = -d[:2, 3] / DT                                                        # velocity of ego in frame t (motion t-1 -> t, seen from t)
    a_now = (sp_causal[t] - sp_causal[t - 1]) / DT
    yr = yaw_of(rel_pose(l2g[t - 1], l2g[t])) / DT
    return np.array([v[0], v[1], sp_causal[t], a_now, yr, pedal[0], pedal[1]], np.float32)

def plan_poses(l2g, t):
    """FUTURE (conditioning only): poses at t+1..t+NPLAN keyframes in the lidar frame at t -> (NPLAN, 4) = x, y, cos(yaw), sin(yaw)."""
    out = []
    for k in range(1, NPLAN + 1):
        r = rel_pose(l2g[t], l2g[t + k]); y = yaw_of(r); out.append([r[0, 3], r[1, 3], math.cos(y), math.sin(y)])
    return np.array(out, np.float32)

def path_target(l2g, t):
    """LABEL: future xy of the ego at +0.5..3.0 s in the lidar frame at t -> (NPLAN, 2)."""
    return plan_poses(l2g, t)[:, :2]

def cv_pose_chain(l2g, t, n):
    """Constant-velocity extrapolation from frames <= t only: pose(t+k) = l2g[t] @ M^k with M = inv(l2g[t-1]) @ l2g[t]. Returns 4x4 list k=0..n."""
    M = rel_pose(l2g[t - 1], l2g[t]); P = [l2g[t]]
    for _ in range(n): P.append(P[-1] @ M)
    return P

def cv_path(l2g, t):
    """BASELINE path: constant-velocity extrapolation (causal) -> (NPLAN, 2) in the lidar frame at t."""
    P = cv_pose_chain(l2g, t, NPLAN)
    return np.stack([rel_pose(l2g[t], P[k])[:2, 3] for k in range(1, NPLAN + 1)]).astype(np.float32)

def brake_label(sp_central, t, thr=1.5, k0=2, k1=4):
    """OLD LABEL (kept as `brake_decel` for comparison): 1 if the ego decelerates harder than `thr` m/s^2 at any keyframe in [t+k0, t+k1]
    (= 1.0 .. 2.0 s ahead). Acceleration at keyframe k = central difference of speed (sp[k+1]-sp[k-1])/(2 dt). Needs frames up to t+k1+1.
    Returns (label in {0,1}, min_accel). Derived from speed, NOT the pedal."""
    acc = [(sp_central[k + 1] - sp_central[k - 1]) / (2 * DT) for k in range(t + k0, t + k1 + 1)]
    m = float(min(acc)); return int(m < -thr), m


# ====================================================================== real brake pedal (nuScenes CAN bus expansion)
# vehicle_monitor (~2 Hz, irregular): brake (pressure 0..126), brake_switch (1 = not pressed; 2 and 4 are pressed states, no 3 occurs in the data),
# vehicle_speed, utime (us). zoesensors (~794 Hz): brake_sensor, which turned out NOT clean (see STAGEC.md: only 52-68 % of high sensor readings
# coincide with a pedal press, 67-93 % of presses show on it), so it is loaded for the causal pedal state's `sensor` field only and NOT used in labels.
ONSET_THR = 5.0                # brake pressure that counts as a real press (raw units). Chosen from the data, see STAGEC.md
STRONG_THR = 12.0              # "strong press" variant
LABEL_KEYS = ("brake_onset", "brake_any", "brake_strong", "brake_decel")
PED_PRE_S = 0.5                # pedal must be up in [t-0.5 s, t] for an onset
PED_WIN = (0.5, 2.0)           # look-ahead window (t+0.5 s, t+2.0 s]
_PED_CACHE = {}

def can_dir_default():
    import os
    for d in (os.environ.get("STAGEC_CAN_DIR"), "/content/work/stagec_brake/can/can_bus", "/content/data/can_bus", "/content/data/nuscenes/can_bus"):
        if d and os.path.isdir(d): return d
    return None

def load_pedal(scene_name, can_dir=None, with_sensor=True):
    """Pedal signals of one scene or None if the scene has no usable CAN data (file missing / empty, the devkit blacklist).
    Returns dict(t (s), brake, sw, speed (m/s), zt (s), zv) as numpy arrays, vehicle_monitor sorted by time."""
    import os, json
    can_dir = can_dir or can_dir_default(); key = (scene_name, can_dir)
    if key in _PED_CACHE: return _PED_CACHE[key]
    out = None
    try:
        vm = json.load(open(os.path.join(can_dir, "%s_vehicle_monitor.json" % scene_name)))
        if len(vm) >= 3:
            vm = sorted(vm, key=lambda x: x["utime"])
            out = dict(t=np.array([x["utime"] for x in vm], np.float64) / 1e6, brake=np.array([x["brake"] for x in vm], np.float64),
                       sw=np.array([x["brake_switch"] for x in vm], np.int64), speed=np.array([x["vehicle_speed"] for x in vm], np.float64) / 3.6,
                       zt=np.zeros(0), zv=np.zeros(0))
            if with_sensor:
                try:
                    zs = json.load(open(os.path.join(can_dir, "%s_zoesensors.json" % scene_name)))
                    out["zt"] = np.array([x["utime"] for x in zs], np.float64) / 1e6; out["zv"] = np.array([x["brake_sensor"] for x in zs], np.float64)
                except Exception: pass
    except Exception: out = None
    _PED_CACHE[key] = out; return out

def pedal_now(ped, ts_us, max_age=1.0):
    """CAUSAL pedal state at a keyframe with timestamp ts_us (us): uses only CAN samples with utime <= ts. -> (pressed 0/1, pressure raw,
    sensor = max brake_sensor over [ts-0.25, ts] or nan). pressed = pressure >= ONSET_THR. None/old sample -> (0, 0, nan)."""
    if ped is None: return 0.0, 0.0, float("nan")
    ts = ts_us / 1e6; i = int(np.searchsorted(ped["t"], ts, side="right")) - 1
    if i < 0 or ts - ped["t"][i] > max_age: return 0.0, 0.0, float("nan")
    p = float(ped["brake"][i]); sens = float("nan")
    if len(ped["zt"]):
        m = (ped["zt"] > ts - 0.25) & (ped["zt"] <= ts)
        if m.any(): sens = float(ped["zv"][m].max())
    return float(p >= ONSET_THR), p, sens

def pedal_labels(ped, ts_us, onset_thr=ONSET_THR, strong_thr=STRONG_THR):
    """LABELS from the real pedal for a keyframe with timestamp ts_us (FUTURE samples are used here, labels only). Returns dict(onset, any, strong)
    each in {1, 0, -1} (-1 = ignored):
      any    : 1 if brake pressure >= onset_thr at any CAN sample in (t+0.5 s, t+2.0 s]            (b: 'pressed at any time in the window')
      strong : 1 if brake pressure >= strong_thr at any sample in the same window                    (c: 'strong press')
      onset  : (a, PRIMARY) like `any`, but only defined when the pedal is up at t: no sample in [t-0.5 s, t] has the switch pressed (!= 1) or
               pressure > 0. If the pedal is already down the onset question is moot -> -1 (ignored in loss/eval, counted in the stats).
    -1 for all three if the scene has no CAN data or no sample falls in the window / the 0.5 s before t."""
    na = dict(onset=-1, any=-1, strong=-1, pre_down=False, no_can=ped is None)
    if ped is None: return na
    ts = ts_us / 1e6; t = ped["t"]; fut = (t > ts + PED_WIN[0]) & (t <= ts + PED_WIN[1]); pre = (t >= ts - PED_PRE_S) & (t <= ts)
    if not fut.any() or not pre.any(): return na
    anyp = int((ped["brake"][fut] >= onset_thr).any()); strong = int((ped["brake"][fut] >= strong_thr).any())
    down = bool(((ped["sw"][pre] != 1) | (ped["brake"][pre] > 0)).any())
    return dict(onset=-1 if down else anyp, any=anyp, strong=strong, pre_down=down, no_can=False)

def build_targets(l2g, can_bus=None, brake_thr=1.5, ped=None, ts_us=None, onset_thr=ONSET_THR, strong_thr=STRONG_THR):
    """Per-scene target builder. l2g: (T,4,4) lidar2global per keyframe; can_bus: optional list of per-keyframe can_bus vectors (BEVFormer layout,
    speed source); ped: load_pedal() result or None; ts_us: per-keyframe sample timestamps (us), needed for the pedal parts.
    Returns dict with 'source' (speed source used) and per-t lists for every t in [WARM, T-NPLAN-1]:
      ego (EGO_DIM,) [past-only, incl. pedal now], plan (NPLAN,4) [FUTURE, conditioning], path (NPLAN,2) [label], path_cv (NPLAN,2) [baseline],
      brake_onset / brake_any / brake_strong (pedal labels, -1 = ignored), brake_decel (old speed-derived 0/1), brake (= brake_onset, primary),
      brake_acc, a_now, pedal_now (pressure), pedal_down_now, sensor_now, pre_down, has_can."""
    l2g = [np.asarray(m, np.float64) for m in l2g]; T = len(l2g)
    sc, cen, src = speed_series(l2g, can_bus)
    out = dict(source=src, T=T, has_can=ped is not None, t=[], ego=[], plan=[], path=[], path_cv=[], brake=[], brake_acc=[], a_now=[], brake_decel=[],
               brake_onset=[], brake_any=[], brake_strong=[], pedal_now=[], pedal_down_now=[], sensor_now=[], pre_down=[])
    for t in range(WARM, T - NPLAN):
        lab, acc = brake_label(cen, t, brake_thr); ts = None if ts_us is None else ts_us[t]
        if ts is not None: pd, pp, ps = pedal_now(ped, ts); pl = pedal_labels(ped, ts, onset_thr, strong_thr)
        else: pd, pp, ps = 0.0, 0.0, float("nan"); pl = dict(onset=-1, any=-1, strong=-1, pre_down=False)
        e = ego_state(l2g, sc, t, (pd, pp))
        out["t"].append(t); out["ego"].append(e); out["plan"].append(plan_poses(l2g, t)); out["path"].append(path_target(l2g, t))
        out["path_cv"].append(cv_path(l2g, t)); out["brake_decel"].append(lab); out["brake_acc"].append(acc); out["a_now"].append(float(e[3]))
        out["brake_onset"].append(pl["onset"]); out["brake_any"].append(pl["any"]); out["brake_strong"].append(pl["strong"]); out["brake"].append(pl["onset"])
        out["pedal_now"].append(pp); out["pedal_down_now"].append(pd); out["sensor_now"].append(ps); out["pre_down"].append(pl["pre_down"])
    return out

def quat_mat(q):
    w, x, y, z = q; n = math.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def l2g_from_info(info):
    """lidar2global 4x4 from an infos entry (same as the dataset's get_data_info)."""
    def T(q, tr):
        m = np.eye(4); m[:3, :3] = quat_mat(q); m[:3, 3] = tr; return m
    return T(info["ego2global_rotation"], info["ego2global_translation"]) @ T(info["lidar2ego_rotation"], info["lidar2ego_translation"])

def scene_stats(infos_pkl, can_dir=None, onset_thr=ONSET_THR, strong_thr=STRONG_THR):
    """Label statistics of every scene in an infos pkl (pure numpy, CPU). One 'position' = a keyframe t in [WARM, T-NPLAN-1] (what the trainer
    samples). Returns dict(n_scenes, n_no_can, positions, no_can_positions, per-label {n_valid, n_pos, rate}, pre_down, ...)."""
    import pickle
    d = pickle.load(open(infos_pkl, "rb"))["infos"]; st = dict(n_scenes=len(d), n_no_can=0, positions=0, no_can_positions=0, no_window_positions=0, pre_down_positions=0)
    cnt = {k: [0, 0] for k in LABEL_KEYS}; no_can = []; dec_all = [0, 0]
    for sn in sorted(d):
        frames = d[sn]; ped = load_pedal(sn, can_dir, with_sensor=False)
        l2g = [l2g_from_info(f) for f in frames]; cb = [f.get("can_bus") for f in frames]
        tg = build_targets(l2g, cb if all(c is not None for c in cb) else None, 1.5, ped, [f["timestamp"] for f in frames], onset_thr, strong_thr)
        n = len(tg["t"]); st["positions"] += n
        if ped is None: st["n_no_can"] += 1; st["no_can_positions"] += n; no_can.append(sn)
        else: st["no_window_positions"] += sum(1 for v in tg["brake_any"] if v < 0); st["pre_down_positions"] += int(sum(tg["pre_down"]))
        vd = np.array(tg['brake_decel']); dec_all[0] += len(vd); dec_all[1] += int(vd.sum())
        for k in LABEL_KEYS:
            v = np.array(tg[k]); v = v[v >= 0] if k != "brake_decel" else (v[:0] if ped is None else v)       # old decel label: only scenes with CAN, same set as the pedal labels
            cnt[k][0] += len(v); cnt[k][1] += int(v.sum())
    for k, (n_, p_) in cnt.items(): st[k] = dict(n_valid=n_, n_pos=p_, rate=(p_ / n_ if n_ else float("nan")))
    st["decel_all_positions"] = dict(n_valid=dec_all[0], n_pos=dec_all[1], rate=dec_all[1] / max(dec_all[0], 1)); st["no_can_scenes"] = no_can; return st

def label_rate(infos_pkl, key="brake_onset", can_dir=None):
    st = scene_stats(infos_pkl, can_dir); return st[key]["rate"]

def future_occ_index(t, h_idx): return t + HK[h_idx]       # keyframe whose label is the target of horizon h_idx (labels exist for every keyframe)


# ====================================================================== geometry on Gaussian anchors (torch)
def safe_sigmoid(x): return torch.sigmoid(torch.clamp(x, -SIGMOID_MAX, SIGMOID_MAX))
def safe_inverse_sigmoid(x):
    x = torch.clamp(x, 1 - LOGIT_MAX, LOGIT_MAX); return torch.log(x / (1 - x))

def anchor_xyz(anchor, pc=PC_RANGE):
    """Same as GaussianWorld cartesian(): logit xyz -> metres. anchor (..., C>=3)."""
    pc = anchor.new_tensor(pc); u = safe_sigmoid(anchor[..., :3])
    return pc[:3] + u * (pc[3:] - pc[:3])

def xyz_to_logit(xyz, pc=PC_RANGE):
    pc = xyz.new_tensor(pc); return safe_inverse_sigmoid((xyz - pc[:3]) / (pc[3:] - pc[:3]))

def ego_warp_anchors(anchor, T_new_from_old, pc=PC_RANGE, kill_opa_idx=10, kill_logit=-9.0):
    """Move Gaussians from the old ego frame to the new one (same arithmetic as the official warp_anchor: centres transformed, the other
    parameters, incl. rotation, left untouched). Gaussians whose centre leaves the box get opacity logit `kill_logit` (removed from the
    rendering) instead of being re-filled: the head always sees a fixed number of Gaussians. anchor (B,G,C); T (4,4) tensor.
    Returns (warped anchor, in_range (B,G) bool, warped xyz in metres, un-clamped)."""
    xyz = anchor_xyz(anchor, pc); R, tr = T_new_from_old[:3, :3].to(anchor), T_new_from_old[:3, 3].to(anchor)
    new = xyz @ R.T + tr
    pcr = anchor.new_tensor(pc); u = (new - pcr[:3]) / (pcr[3:] - pcr[:3])
    ok = ((u > 1 - LOGIT_MAX) & (u < LOGIT_MAX)).all(-1)
    out = torch.cat([safe_inverse_sigmoid(u), anchor[..., 3:]], -1)
    if kill_opa_idx is not None and anchor.shape[-1] > kill_opa_idx:
        op = out[..., kill_opa_idx]; out = out.clone(); out[..., kill_opa_idx] = torch.where(ok, op, torch.full_like(op, kill_logit))
    return out, ok, new


# ====================================================================== the model
import contextlib
def _ac(x):
    """bf16 autocast for the attention/MLP blocks on GPU only (CPU smoke runs fp32)."""
    return torch.autocast("cuda", dtype=torch.bfloat16) if x.is_cuda else contextlib.nullcontext()

class MLP(nn.Module):
    def __init__(s, i, h, o, n=2):
        super().__init__(); L = []; d = i
        for _ in range(n - 1): L += [nn.Linear(d, h), nn.GELU()]; d = h
        L.append(nn.Linear(d, o)); s.net = nn.Sequential(*L)
    def forward(s, x): return s.net(x)

def gaussian_tokens(anchor, feat):
    """Per-Gaussian input vector (centre in metres/50, remaining anchor params clamped, instance feature). anchor (B,G,C), feat (B,G,Df)."""
    xyz = anchor_xyz(anchor) / 50.0; rest = anchor[..., 3:].clamp(-12, 12) / 4.0
    return torch.cat([xyz, rest, feat], -1)

class DynBlock(nn.Module):
    """One roll-forward step: FiLM(action) + global self-attention over the Gaussians + MLP -> per-Gaussian update of every anchor parameter.
    Zero-initialised output, so an untrained block is exactly the plain ego-warp (the 'gauss-warp' baseline)."""
    def __init__(s, n_in, anc_dim, d=128, heads=4, act_dim=128, max_move=12.0):
        super().__init__(); s.max_move = max_move; s.anc_dim = anc_dim
        s.inp = nn.Sequential(nn.LayerNorm(n_in), nn.Linear(n_in, d), nn.GELU())
        s.film = nn.Linear(act_dim, 2 * d); nn.init.zeros_(s.film.weight); nn.init.zeros_(s.film.bias)
        s.n1 = nn.LayerNorm(d); s.attn = nn.MultiheadAttention(d, heads, batch_first=True); s.n2 = nn.LayerNorm(d); s.ff = MLP(d, 2 * d, d)
        s.out = nn.Linear(d, anc_dim); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, tok, act):
        h = s.inp(tok); g, b = s.film(act).chunk(2, -1); h = h * (1 + g[:, None]) + b[:, None]
        x = s.n1(h); a, _ = s.attn(x, x, x, need_weights=False); h = h + a; h = h + s.ff(s.n2(h))
        o = s.out(h); dxyz = s.max_move * torch.tanh(o[..., :3] / s.max_move)            # metres
        return dxyz, o[..., 3:]                                                           # (metres, logit deltas of scale/rot/opa/semantics)

class AttnPool(nn.Module):
    """K learned queries (+ ego-state) cross-attend over the Gaussians -> one vector. Permutation invariant in the Gaussians."""
    def __init__(s, n_in, d=128, K=8, heads=4, ego_dim=EGO_DIM):
        super().__init__(); s.q = nn.Parameter(torch.randn(K, d) * 0.1); s.tok = nn.Sequential(nn.LayerNorm(n_in), nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, d))
        s.ego = MLP(ego_dim, d, d); s.attn = nn.MultiheadAttention(d, heads, batch_first=True); s.norm = nn.LayerNorm(d); s.K = K; s.d = d
    def forward(s, tok, ego):
        q = s.q[None] + s.ego(ego / s.ego_scale(ego))[:, None]; k = s.tok(tok)
        o, _ = s.attn(q, k, k, need_weights=False); return s.norm(o + q).flatten(1)       # B, K*d
    @staticmethod
    def ego_scale(e): return e.new_tensor([10., 10., 10., 3., 0.5, 1., 20.])

class StageC(nn.Module):
    """forecast (plan-conditioned roll-forward) + path head + brake head. State = (anchor (B,G,C), instance_feature (B,G,Df)) from Stage B."""
    def __init__(s, anc_dim=29, feat_dim=128, d=128, K=8):
        super().__init__(); s.anc_dim = anc_dim; n_in = 3 + (anc_dim - 3) + feat_dim + 3 + 1     # tok + warped xyz/50 + in_range flag
        s.plan_enc = MLP(NPLAN * 4 + 8 + EGO_DIM, 2 * d, d)                                            # full plan, this step's own segment (2 poses), ego state
        s.hor = nn.Embedding(len(HK), d); s.act_norm = nn.LayerNorm(d)
        s.dyn = DynBlock(n_in, anc_dim, d=d, act_dim=d)
        n_pool = 3 + (anc_dim - 3) + feat_dim
        s.pool_path = AttnPool(n_pool, d, K); s.pool_brake = AttnPool(n_pool, d, K)
        s.path_head = MLP(K * d, 2 * d, NPLAN * 2); s.brake_head = MLP(K * d, d, 1)
        nn.init.zeros_(s.path_head.net[-1].weight); nn.init.zeros_(s.path_head.net[-1].bias)
        nn.init.zeros_(s.brake_head.net[-1].weight); nn.init.constant_(s.brake_head.net[-1].bias, -2.0)

    # ---- action embedding for step h (interval between horizon h-1 and h)
    def action(s, plan, ego, h):
        """plan (B,NPLAN,4) FUTURE poses rel. to t (conditioning); ego (B,5) past-only; h = 0,1,2. The step's own segment = the two plan poses
        inside the interval re-expressed relative to the pose at the interval start (what the ego does next, in its own frame)."""
        B = plan.shape[0]; k0 = 0 if h == 0 else HK[h - 1]; k1 = HK[h]
        seg = []
        for k in (k0 + 1, k1) if k1 - k0 > 1 else (k1,):
            seg.append(plan[:, k - 1])
        seg = torch.stack(seg + [seg[-1]] * (2 - len(seg)), 1)                                   # (B,2,4)
        if k0 > 0:                                                                                 # relative to the interval start pose
            p0 = plan[:, k0 - 1]; c, sn = p0[:, 2], p0[:, 3]
            dx = seg[..., 0] - p0[:, None, 0]; dy = seg[..., 1] - p0[:, None, 1]
            x = c[:, None] * dx + sn[:, None] * dy; y = -sn[:, None] * dx + c[:, None] * dy
            dc = seg[..., 2] * c[:, None] + seg[..., 3] * sn[:, None]; ds = seg[..., 3] * c[:, None] - seg[..., 2] * sn[:, None]
            seg = torch.stack([x, y, dc, ds], -1)
        e = torch.cat([plan.flatten(1) / s._ps(plan), seg.flatten(1) / 5.0, ego / AttnPool.ego_scale(ego)], -1)
        return s.act_norm(s.plan_enc(e) + s.hor.weight[h][None])
    @staticmethod
    def _ps(plan): return plan.new_tensor([30., 30., 1., 1.] * NPLAN)

    def forecast(s, anchor, feat, plan, ego, T_steps, learned=True):
        """Roll the state forward 1 s -> 2 s -> 3 s. T_steps[h] = 4x4 (new frame from old frame) for each 1-s step, built from the FUTURE poses
        (the plan). Returns list of 3 anchors (B,G,C) ready for the occupancy head. learned=False -> pure ego-warp (diagnostic baseline)."""
        outs = []; a = anchor
        for h in range(len(HK)):
            w, ok, new_xyz = ego_warp_anchors(a, T_steps[h])
            if learned:
                tok = torch.cat([gaussian_tokens(a, feat), (new_xyz / 50.0).clamp(-3, 3), ok[..., None].to(a.dtype)], -1)
                with _ac(a):
                    dxyz, drest = s.dyn(tok, s.action(plan, ego, h))
                dxyz, drest = dxyz.float(), drest.float()
                pcr = a.new_tensor(PC_RANGE); xyz = (new_xyz + dxyz)
                u = (xyz - pcr[:3]) / (pcr[3:] - pcr[:3]); ok2 = ((u > 1 - LOGIT_MAX) & (u < LOGIT_MAX)).all(-1)
                new = torch.cat([safe_inverse_sigmoid(u), w[..., 3:] + drest], -1)
                if new.shape[-1] > 10: new[..., 10] = torch.where(ok2, new[..., 10], torch.full_like(new[..., 10], -9.0))
                w = new
            outs.append(w); a = w            # the rolled state is carried to the next step (feat stays: the dynamics act on the explicit parameters)
        return outs

    def decide(s, anchor, feat, ego):
        """Path + brake from the state and the PAST-ONLY ego state. No plan input."""
        tok = gaussian_tokens(anchor, feat)
        with _ac(anchor):
            p = s.path_head(s.pool_path(tok, ego)); b = s.brake_head(s.pool_brake(tok, ego))
        return p.float().view(-1, NPLAN, 2) * 10.0, b.float().squeeze(-1)


def plan_steps(l2g, t, device):
    """4x4 transforms (new frame from old frame) for the three 1-s steps, from the FUTURE poses at t, t+2, t+4, t+6 (the plan)."""
    ks = (0,) + HK; out = []
    for i in range(len(HK)):
        out.append(torch.as_tensor(np.linalg.inv(np.asarray(l2g[t + ks[i + 1]])) @ np.asarray(l2g[t + ks[i]]), dtype=torch.float32, device=device))
    return out


# ====================================================================== metrics (numpy)
def auroc(y, s):
    y = np.asarray(y, np.int64); s = np.asarray(s, np.float64); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    order = np.argsort(s, kind="mergesort"); ss = s[order]; ranks = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]: j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1; i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def average_precision(y, s):
    y = np.asarray(y, np.int64); s = np.asarray(s, np.float64)
    if y.sum() == 0: return float("nan")
    o = np.argsort(-s, kind="mergesort"); y = y[o]; tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())

def path_l2(pred, gt):
    """pred, gt (N, NPLAN, 2) -> dict: L2 'at' 1/2/3 s (mean over samples of the Euclidean error at that time) and the ST-P3 style average over
    0.5..t (mean of the errors up to t). Metres."""
    e = np.linalg.norm(np.asarray(pred) - np.asarray(gt), axis=-1)               # N, NPLAN
    r = {}
    for h, k in zip(HORIZON_S, HK): r["L2@%ds" % h] = float(e[:, k - 1].mean()); r["L2avg<=%ds" % h] = float(e[:, :k].mean())
    return r

def conf_matrix(pred, lab, n=18):
    """pred/lab integer arrays (any shape); voxels with lab == 0 (outside the wedge / ignored) are skipped. [gt, pred]."""
    m = lab != 0; return np.bincount(lab[m].astype(np.int64) * n + pred[m].astype(np.int64), minlength=n * n).reshape(n, n)

def occ_stats(cm):
    cm = np.asarray(cm, np.float64); tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    iou = np.where(tp + fn > 0, tp / np.maximum(tp + fp + fn, 1), np.nan); v = iou[1:17]; v = v[~np.isnan(v)]
    inter = cm[1:17, 1:17].sum(); g = cm[1:17].sum(); p = cm[:, 1:17].sum()
    return dict(miou=float(v.mean()) if len(v) else float("nan"), iou_geo=float(inter / max(g + p - inter, 1)))

def warp_grid(grid, T_new_from_old, fill=EMPTY):
    """Slide an occupancy class grid (200,200,16 uint8/long numpy or torch) with an ego transform (same maths as stream_eval_lib.egowarp_t:
    new voxel centre -> old frame via the inverse). T_new_from_old maps old-frame points to the new frame."""
    g = torch.as_tensor(grid); T = np.linalg.inv(np.asarray(T_new_from_old, np.float64))       # new -> old
    ax = [(torch.arange(n, dtype=torch.float32) + 0.5) * VOX + float(PC_MIN[i]) for i, n in enumerate(GRID)]
    c = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    R = torch.as_tensor(T[:3, :3], dtype=torch.float32); tr = torch.as_tensor(T[:3, 3], dtype=torch.float32)
    ix = torch.floor((c @ R.T + tr - torch.as_tensor(PC_MIN)) / VOX).long(); gs = torch.as_tensor(GRID)
    ok = ((ix >= 0) & (ix < gs)).all(1); out = torch.full((int(np.prod(GRID)),), fill, dtype=g.dtype)
    flat = (ix[:, 0] * GRID[1] + ix[:, 1]) * GRID[2] + ix[:, 2]; out[ok] = g.reshape(-1)[flat[ok]]
    return out.reshape(GRID).numpy()


# ====================================================================== GaussianWorld-dependent pieces (lazy imports)
def register_dataset():
    """Registers StageCDataset: the official stream dataset + per-frame absolute pose / timestamp / can_bus / image path in metas (needed for the
    plan, the path labels and the brake labels; the official one only exposes consecutive-pair lidar2global). Call after sys.path has the repo."""
    import os
    from dataset import OPENOCC_DATASET
    import dataset.dataset_nusc_surroundocc_stream as d2
    Base = d2.NuScenes_Scene_SurroundOcc_Dataset_Stream
    if "StageCDataset" in OPENOCC_DATASET.module_dict: return OPENOCC_DATASET.module_dict["StageCDataset"]
    @OPENOCC_DATASET.register_module()
    class StageCDataset(Base):
        def __getitem__(self, index):
            if self.num_frames is None: start, end = 0, self.scene_lens[index]
            else:
                while self.scene_lens[index] - self.num_frames <= 0: index = np.random.randint(0, len(self.scene_lens))
                start = np.random.randint(0, self.scene_lens[index] - self.num_frames); end = start + self.num_frames
            sn = self.scene_names[index]; imgs_seq, metas_seq, occ_seq = [], [], []; prev = None
            for i in range(start, end):
                info = self.nusc_infos[sn][i]; di = self.get_data_info(info)
                imgs_seq.append(np.stack([d2.imread(f, 'unchanged').astype(np.float32) for f in di['img_filename']], 0))   # d2.imread: the cache patch lives there
                m = {'scene_name': sn, 'lidar2img': [di['lidar2img']], 'pose': np.asarray(di['lidar2global'], np.float64), 'frame_idx': i,
                     'timestamp': info.get('timestamp'), 'can_bus': info.get('can_bus'), 'img_path': di['img_filename'][0]}
                if prev is not None: m['lidar2global'] = [prev, di['lidar2global']]
                prev = di['lidar2global']; metas_seq.append([m])
                lf = np.load(os.path.join('data/surroundocc', di['pts_filename'].split('/')[-1] + '.npy'))
                occ = np.ones(self.grid_size_occ, dtype=np.int64) * self.empty_idx; occ[lf[:, 0], lf[:, 1], lf[:, 2]] = lf[:, 3]; occ_seq.append(occ)
            return np.stack(imgs_seq, 0), metas_seq, np.stack(occ_seq, 0)
    return StageCDataset

def scene_targets_from_metas(metas_seq, brake_thr=1.5, can_dir=None):
    """metas_seq = metas[0] from the loader (list over frames of [dict]); returns (l2g list, targets dict). can_bus (speed source) used only if every
    frame has one; the real brake pedal comes from the CAN bus expansion files via the scene name + sample timestamps (None -> pedal labels -1)."""
    l2g = [np.asarray(m[0]['pose'], np.float64) for m in metas_seq]
    cb = [m[0].get('can_bus') for m in metas_seq]; ts = [m[0].get('timestamp') for m in metas_seq]
    ped = load_pedal(metas_seq[0][0]['scene_name'], can_dir) if all(t is not None for t in ts) else None
    return l2g, build_targets(l2g, cb if all(c is not None for c in cb) else None, brake_thr, ped, ts if ped is not None else None)

@torch.no_grad()
def stream_states(model, imgs, metas_seq, label):
    """Run the (frozen, eval-mode) Stage B model over the whole window exactly as run_stream.evaluate does (no history drop), yielding for each
    frame i: (i, out) where out['history_anchor'] = [anchor (1,1,G,C), feat (1,1,G,Df)] is the state AFTER seeing frames <= i and
    out['ce_input'] the occupancy of frame i."""
    h = None
    for i in range(imgs.shape[1]):
        out = model(imgs=imgs[:, i], metas=metas_seq[i], label=label[:, i:i + 1], history_anchor=h); h = out["history_anchor"]
        yield i, out

def decode_future(head, anchor, label, mask):
    """Decode one rolled-forward anchor set with the existing occupancy head against the FUTURE frame's label/mask. anchor (B,G,C)."""
    head.mask = torch.as_tensor(mask, device=anchor.device); head.box = None
    o = head(anchors=anchor[:, None], label=label[:, None] if label.dim() == 4 else label, output_dict={})   # label (1,200,200,16) -> (1,1,...)
    return o


def load_stage_b(cfg, ckpt, device="cuda"):
    """Build the Stage B streaming model from cfg and load `ckpt` (run_stream.py best/final/ckpts/step_N.pth: dict with 'model'). Everything is frozen + eval."""
    from model import build_model
    m = build_model(cfg.model); c = torch.load(ckpt, map_location="cpu"); sd = c.get("model", c.get("state_dict", c)) if isinstance(c, dict) else c
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}; msd = m.state_dict(); sd = {k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}
    miss = [k for k in msd if k not in sd and not k.startswith("future_decoder")]
    assert not miss, ("Stage B checkpoint misses model keys", miss[:10])
    m.load_state_dict(sd, strict=False)
    for q in m.parameters(): q.requires_grad_(False)
    return m.to(device).eval(), c.get("step") if isinstance(c, dict) else None

def make_loader(cfg, train, num_frames=None, nsamp=None, workers=4, imageset=None):
    """DataLoader over StageCDataset + the config's FrontStreamWrapper (batch 1 scene window). train -> random windows of `num_frames` (with replacement, nsamp of them)."""
    from torch.utils.data import DataLoader, RandomSampler
    from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER, custom_collate_fn
    register_dataset()
    dc = dict(cfg.train_dataset_config if train else cfg.val_dataset_config); dc["type"] = "StageCDataset"
    if imageset: dc["imageset"] = imageset
    dc["num_frames"] = num_frames if train else None
    w = OPENOCC_DATAWRAPPER.build(cfg.train_wrapper_config if train else cfg.val_wrapper_config, default_args={'in_dataset': OPENOCC_DATASET.build(dc)})
    return DataLoader(w, batch_size=1, sampler=RandomSampler(w, replacement=True, num_samples=nsamp) if train else None, shuffle=False,
                      num_workers=workers, collate_fn=custom_collate_fn, pin_memory=True, prefetch_factor=2 if workers else None)

def state_of(out):
    """(anchor (1,G,C), feat (1,G,Df)) of the Stage B state after the current frame (detached)."""
    a, f = out["history_anchor"]; return a[:, 0].float(), f[:, 0].float()

def to_t(x, dev): return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)[None]
