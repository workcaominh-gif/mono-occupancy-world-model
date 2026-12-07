"""Front-camera (CAM_FRONT only) variants of GaussianWorld/GaussianFormer pieces. Our own model; the released code is
imported unmodified from the cloned repo (cwd = repo, so `dataset`, `model`, `utils` import). Nothing here changes it.
Registers: FrontWrapper (dataset wrapper, adds frustum mask + IGNORE labels), FrontLifter (anchors only in the frustum),
FrontHead (queries only frustum voxels; covariance maths in fp32), FrontSegmentor (bf16 ResNet only)."""
import os, numpy as np, torch, torch.nn as nn
from mmengine import MODELS
from dataset import OPENOCC_DATAWRAPPER
from dataset.dataset_wrapper_nusc_occ import NuScenes_Scene_Occ_DatasetWrapper
from model.lifter.gaussian_lifter import GaussianLifter
from model.head.gaussian_occ_head import GaussianOccHead
from model.segmentor.gaussian_segmentor_stream import GaussianSegmentorStream
from model.encoder.gaussian_encoder.utils import safe_inverse_sigmoid, LOGIT_MAX, get_rotation_matrix

if os.environ.get("FRONT_BGR") == "1":   # FlashOcc-init run ONLY: M0 saw B,G,R channel order (PIL RGB + to_rgb=True swap, see docs/flashocc_code_notes). Cached images are BGR -> no swap.
    import dataset.dataset_wrapper_nusc_occ as _w1, dataset.dataset_wrapper_nusc_occ_stream as _w2
    _w1.img_norm_cfg["to_rgb"] = False; _w2.img_norm_cfg["to_rgb"] = False

from loss import GPD_LOSS
from loss.base_loss import BaseLoss
from utils.lovasz_losses import lovasz_hinge_flat

@GPD_LOSS.register_module()
class FrontBinaryLovasz(BaseLoss):
    """Binary (occupied vs empty) Lovasz hinge over ALL labelled front-wedge voxels (label != ignore_label; outside-wedge voxels are label 0 = ignore),
    one term per returned encoder layer, averaged. Logit = logsumexp(class logits 1..empty_idx-1) - logit(empty). Label 1 = occupied (1..16), 0 = empty."""
    def __init__(self, weight=1.0, empty_idx=17, ignore_label=0, input_dict=None, **kw):
        super().__init__(weight)
        self.input_dict = input_dict or {'ce_input': 'ce_input', 'ce_label': 'ce_label'}
        self.empty_idx = empty_idx; self.ignore_label = ignore_label
        self.loss_func = self.lov
    def lov(self, ce_input, ce_label):
        ls = []
        for f in range(ce_input.shape[0]):
            lab = ce_label[f].long().flatten(); v = lab != self.ignore_label
            x = ce_input[f].float().flatten(1)[:, v]                       # C, P
            logit = torch.logsumexp(x[1:self.empty_idx], 0) - x[self.empty_idx]
            ls.append(lovasz_hinge_flat(logit, (lab[v] != self.empty_idx).float()))
        return torch.stack(ls).mean()

PC_MIN = np.array([-50., -50., -5.]); RES = 0.5; GRID = (200, 200, 16)

def voxel_centres():
    ax = [np.arange(n) * RES + 0.5 * RES + PC_MIN[i] for i, n in enumerate(GRID)]
    g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)   # (200*200*16, 3) in [x,y,z] lidar frame, same order as head.gt_xyz
    return np.concatenate([g, np.ones((len(g), 1))], 1)
_VC = voxel_centres()

# ---- FRONT_CROP=1 (opt-in, default OFF): the head/loss/eval only touch the tight index bounding box of the front wedge.
# pc_range / Gaussian parameterisation are NOT changed (lifter+encoder see the full 100 m range); only the output grid of the head shrinks.
CROP = os.environ.get("FRONT_CROP") == "1"
def crop_box(mask_path=None, margin=3):
    """Tight index box (tuple of 3 slices) of the nominal wedge UNION its x-mirror (flip augmentation mirrors the wedge about the optical
    axis, which is not exactly x=0), +margin voxels in x/y. Per sample the segmentor re-checks the sample's own mask lies inside the box
    and falls back to the full grid if not, so the result is always identical to the full-grid path."""
    m = np.load(mask_path or os.environ.get("FRONT_MASK_NPY", "/content/front_out/front_mask.npy")); m = m | m[::-1]
    sl = []
    for ax, mg in ((0, margin), (1, margin), (2, 0)):
        o = tuple(i for i in range(3) if i != ax); w = np.nonzero(m.any(o))[0]
        sl.append(slice(max(0, int(w[0]) - mg), min(m.shape[ax], int(w[-1]) + 1 + mg)))
    return tuple(sl)

def uncrop(out):
    """Scatter a cropped head output back to the full (F,18,200,200,16) volume (zeros outside the box) and full label. No-op if not cropped.
    For demos/visualisation that expect the full grid; eval/loss should use the cropped tensors directly."""
    box = out.get("front_box")
    if box is None: return out
    ci = out["ce_input"]; cl = out["ce_label"]
    fi = ci.new_zeros(ci.shape[:2] + GRID); fi[(slice(None), slice(None)) + box] = ci
    fl = cl.new_zeros((cl.shape[0],) + GRID); fl[(slice(None),) + box] = cl
    out["ce_input"], out["ce_label"], out["front_box"] = fi, fl, None
    return out

def frustum_mask(lidar2img, img_aug, img_hw):
    """Identical arithmetic to DeformableFeatureAggregation.prepare_metas/project_points (so mask == what the model can see).
    lidar2img (4,4) col-vector convention, img_aug (4,4) ImageAug3D matrix, img_hw = (H, W) of the (padded) network input.
    Returns bool (200,200,16): voxel centre projects inside the image at depth>0."""
    ida = np.array(img_aug, dtype=np.float64).copy()
    ida[:2, 2] = ida[:2, 3]; ida[:2, 3] = 0.
    P = ida @ np.array(lidar2img, dtype=np.float64)
    p = _VC @ P.T
    d = p[:, 2]; u = p[:, 0] / np.clip(d, 1e-5, None) / img_hw[1]; v = p[:, 1] / np.clip(d, 1e-5, None) / img_hw[0]
    return ((d > 1e-5) & (u > 0) & (u < 1) & (v > 0) & (v < 1)).reshape(GRID)

@OPENOCC_DATAWRAPPER.register_module()
class FrontWrapper(NuScenes_Scene_Occ_DatasetWrapper):
    """Pkl must contain only CAM_FRONT per keyframe (prep_front.py fixpkl). Adds metas['front_mask']; label := 0 (IGNORE) outside it.
    cam_index lets the 6-camera reference reuse this with the full pkl (index of CAM_FRONT in cams)."""
    def __init__(self, in_dataset, cam_index=0, **kw):
        super().__init__(in_dataset, **kw); self.cam_index = cam_index
    def __getitem__(self, index):
        imgs, metas, occ = super().__getitem__(index)
        c = self.cam_index
        m = frustum_mask(np.array(metas['lidar2img'][0])[c], metas['img_aug_matrix'][0, c], imgs.shape[-2:])
        occ = occ.copy(); occ[:, ~m] = 0
        metas['front_mask'] = m
        return imgs, metas, occ

@MODELS.register_module()
class FrontLifter(GaussianLifter):
    """Anchors initialised uniformly inside the nominal front frustum (mask .npy), count = num_anchor."""
    def __init__(self, mask_path, pc_range=(-50., -50., -5., 50., 50., 3.), seed=0, **kw):
        super().__init__(**kw)
        m = np.load(mask_path); idx = np.argwhere(m)
        rng = np.random.RandomState(seed)
        sel = idx[rng.randint(0, len(idx), self.num_anchor)] + rng.rand(self.num_anchor, 3)   # jitter inside the voxel
        xyz = sel * RES + PC_MIN
        pr = np.array(pc_range); u = (xyz - pr[:3]) / (pr[3:] - pr[:3])
        a = self.anchor_init.clone() if torch.is_tensor(self.anchor_init) else torch.tensor(self.anchor_init)
        a[:, :3] = safe_inverse_sigmoid(torch.tensor(u, dtype=torch.float))
        self.anchor_init = a; self.anchor.data = a.clone()

@MODELS.register_module()
class FrontHead(GaussianOccHead):
    """Same splat aggregation as GaussianOccHead but only the frustum voxels are queried (the rest are IGNORE anyway);
    outputs are scattered back into the full (F,18,200,200,16) volume (zeros outside). Gaussian params/covariance in fp32."""
    mask = None   # set by FrontSegmentor each step: bool tensor (200,200,16) on cuda
    box = None    # FRONT_CROP: tuple of 3 slices (set per step by FrontSegmentor) or None = full grid
    def prepare_gaussian_args(self, gaussians):
        """FRONT_GPU_INV=1 (opt-in, default OFF): identical to GaussianOccHead.prepare_gaussian_args except the covariance inverse.
        Upstream does Cov.cpu().inverse().cuda() (a device sync + CPU LU every step). Cov = M^T M with M = S R, so Cov = R^T S^2 R and
        Cov^-1 = R^T S^-2 R exactly (R orthonormal), computed on the GPU in fp32, autograd-differentiable."""
        if os.environ.get("FRONT_GPU_INV") != "1": return super().prepare_gaussian_args(gaussians)
        means, scales, rotations = gaussians.means, gaussians.scales, gaussians.rotations
        opacities, origi_opa = gaussians.semantics, gaussians.opacities
        if origi_opa.numel() == 0: origi_opa = torch.ones_like(opacities[..., :1], requires_grad=False)
        if self.with_emtpy:
            assert opacities.shape[-1] == self.num_classes - 1
            opacities = torch.cat([opacities, torch.zeros_like(opacities[..., :1])], dim=-1)
            means = torch.cat([means, self.empty_mean.clone().repeat([means.shape[0], 1, 1])], dim=1)
            scales = torch.cat([scales, self.empty_scale.clone().repeat([scales.shape[0], 1, 1])], dim=1)
            rotations = torch.cat([rotations, self.empty_rot.clone().repeat([rotations.shape[0], 1, 1])], dim=1)
            empty_sem = self.empty_sem.clone().repeat([opacities.shape[0], 1, 1]); empty_sem[..., self.empty_label] += self.empty_scalar
            opacities = torch.cat([opacities, empty_sem], dim=1)
            origi_opa = torch.cat([origi_opa, self.empty_opa.clone().repeat([origi_opa.shape[0], 1, 1])], dim=1)
        R = get_rotation_matrix(rotations)                              # b, g, 3, 3
        CovInv = torch.matmul(R.transpose(-1, -2) * (1.0 / (scales * scales)).unsqueeze(-2), R)   # R^T diag(1/s^2) R
        return means, origi_opa, opacities, scales, CovInv

    def forward(self, anchors, label, output_dict):
        B, F, G, _ = anchors.shape
        anchors = anchors.flatten(0, 1).float()
        gaussians = self.anchor2gaussian(anchors)
        means, origi_opa, opacities, scales, CovInv = self.prepare_gaussian_args(gaussians)
        box = self.box
        if box is None:
            mflat = self.mask.flatten(); xyz = self.gt_xyz.flatten(1, 3).float()[:, mflat]            # 1, M, 3
            shape = label.shape[2:]; lab = label.squeeze(0)
        else:   # same voxel centres (same fp32 values, same voxel size), just indexed inside the box
            mb = self.mask[box]; mflat = mb.flatten(); shape = tuple(mb.shape)
            xyz = self.gt_xyz[(slice(None),) + box].flatten(1, 3).float()[:, mflat]
            lab = label.squeeze(0)[(slice(None),) + box].contiguous()
        origi_opa = origi_opa.flatten(1, 2)
        sem = []
        for i in range(F):
            sem.append(self.aggregator(xyz, means[i:i+1], origi_opa[i:i+1], opacities[i:i+1], scales[i:i+1], CovInv[i:i+1]))  # M, c
        sem = torch.stack(sem, 0)                                     # F, M, c
        full = sem.new_zeros(F, mflat.numel(), sem.shape[-1]); full[:, mflat] = sem
        output_dict.update({'ce_input': full.transpose(1, 2).unflatten(-1, shape), 'ce_label': lab, 'front_box': box})
        return output_dict

@MODELS.register_module()
class FrontSegmentor(GaussianSegmentorStream):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        fd = getattr(self, "future_decoder", None)
        if fd is not None: object.__setattr__(fd, "_lifter", self.lifter)   # plain attribute (not a registered submodule): FRONT_RESEED_FRAC / FRONT_HIST_GATE read the frozen lifter anchors
        if os.environ.get("FRONT_CAM_MISSING_EMB") == "1":   # opt-in (default OFF = no extra key): learned 'camera missing' vector fed as the image evidence during a blackout, one per deformable image layer; zero-init = the old all-zero evidence
            dfa = [l for l in self.encoder.layers if l.__class__.__name__ == "DeformableFeatureAggregation"]
            self.cam_missing = nn.Parameter(torch.zeros(len(dfa), dfa[0].embed_dims))
    def extract_img_feat(self, imgs):
        B, N, C, H, W = imgs.size()
        # FRONT_AMP env: bf16 (default; L4/A100) | fp16 (T4: no fast bf16; the trainer then uses a GradScaler) | fp32
        amp = os.environ.get("FRONT_AMP", "bf16")
        with torch.autocast("cuda", dtype=torch.float16 if amp == "fp16" else torch.bfloat16, enabled=amp != "fp32"):   # ResNet only; FPN + all else fp32
            f = self.backbone(imgs.reshape(B * N, C, H, W))
        f = self.neck([x.float() for x in (list(f.values()) if isinstance(f, dict) else f)])
        return [x.float().view(B, N, *x.shape[1:]) for x in f]
    def forward(self, imgs=None, metas=None, label=None, history_anchor=None, **kw):
        m = metas[0]['front_mask'] if isinstance(metas[0], dict) and 'front_mask' in metas[0] else None
        self.head.mask = torch.as_tensor(m, device=imgs.device)
        self.head.box = None
        if CROP and m is not None:
            if not hasattr(self, "_box"): self._box = crop_box()
            if m[self._box].sum() == m.sum(): self.head.box = self._box     # else: this sample's wedge pokes out of the box -> full grid (exact)
        fd = getattr(self, "future_decoder", None)
        if fd is None or not getattr(fd, "track_age", False):   # RESEED / GATE off: exactly the upstream path
            return super().forward(imgs=imgs, metas=metas, label=label, history_anchor=history_anchor)
        age_in = None   # RESEED / GATE on: the history is [anchor, instance_feature, age]; age (1,1,G) long = frames a slot has been carried since it was (re)seeded
        if history_anchor is not None and len(history_anchor) > 2: age_in = history_anchor[2]; history_anchor = history_anchor[:2]
        fd._age_in = age_in; fd._age_out = None
        try: out = super().forward(imgs=imgs, metas=metas, label=label, history_anchor=history_anchor)
        finally: fd._age_in = None
        ha = out["history_anchor"]; age = fd._age_out; fd._age_out = None
        if age is None: age = torch.zeros(ha[0].shape[:-1], dtype=torch.long, device=ha[0].device)   # frame 0 / history dropped: every slot is fresh
        out["history_anchor"] = [ha[0], ha[1], age.detach()]
        return out


# ---------------------------------------------------------------- fast cached images (speed only; same model/method)
_CACHE = {}
def install_cache(cache_dir, scale):
    """Replace JPEG decode by a lookup in the uint8 memmap built by build_cache.py (cv2 bilinear resize by `scale`, BGR like mmcv.imread).
    The cached image is already resized, so the wrapper must use resize_lim=[1,1] and every lidar2img is pre-multiplied by diag(s,s,1,1)
    (exactly what ImageAug3D's resize does to the intrinsics) -> identical projection geometry to the on-the-fly 0.5-resize path."""
    import json, dataset.dataset_nusc_surroundocc as d1, dataset.dataset_nusc_surroundocc_stream as d2
    tag = f"{scale:g}"; meta = json.load(open(f"{cache_dir}/front_s{tag}.json")); path = f"{cache_dir}/front_s{tag}.u8"
    import os
    def imread(fn, flag="unchanged"):
        mm = _CACHE.get(os.getpid())
        if mm is None: mm = _CACHE[os.getpid()] = np.memmap(path, np.uint8, "r", shape=(meta["n"], meta["H"], meta["W"], 3))
        return mm[meta["idx"][os.path.basename(fn)]]
    S = np.diag([scale, scale, 1., 1.])
    for mod, cls in ((d1, d1.NuScenes_Scene_SurroundOcc_Dataset), (d2, d2.NuScenes_Scene_SurroundOcc_Dataset_Stream)):
        mod.imread = imread; orig = cls.get_data_info
        def gdi(self, info, _o=orig):
            r = _o(self, info); r["lidar2img"] = [S @ m for m in r["lidar2img"]]; return r
        cls.get_data_info = gdi
    return meta

class _FW:   # shared: FrontWrapper variants read img_shape from the padded images (fixes the ref crash) and add the frustum mask
    pass

@OPENOCC_DATAWRAPPER.register_module()
class FrontStreamWrapper(NuScenes_Scene_Occ_DatasetWrapper):
    """Stream (consecutive keyframes) wrapper for ONE camera. Official stream wrapper hard-codes 6 cams/frame (img_shape[6*i:6*(i+1)]); this
    does the same transforms for N=1. metas is the official list-of-[dict] per frame; every dict gets front_mask."""
    def __getitem__(self, index):
        imgs, metas, occ = self.dataset[index]
        F, N, H, W, C = imgs.shape
        d = {'img': imgs.reshape(F * N, H, W, C)}
        for t in self.transforms: d = t(d)
        im = np.stack([x.transpose(2, 0, 1) for x in d['img']], 0).reshape(F, N, -1, *d['img'][0].shape[:2])
        aug = np.stack(d['img_aug_matrix'], 0).reshape(F, N, 4, 4)
        occ = occ.copy()
        for i in range(F):
            metas[i][0]['img_shape'] = d['img_shape'][N * i:N * (i + 1)]
            metas[i][0]['img_aug_matrix'] = aug[i:i + 1]
            m = frustum_mask(np.array(metas[i][0]['lidar2img'][0])[0], aug[i, 0], d['img_shape'][N * i][:2])
            metas[i][0]['front_mask'] = m; occ[i, ~m] = 0
        return im, metas, occ

from model.decoder.gaussian_decoder.gaussian_decoder_stream import GaussianDecoderStream

AGE_MAX = 63
def _param_idx(c):   # anchor columns that are carried logits: scale (3:6), opacity+semantics (10:); xyz and rotation are not blended
    return list(range(3, 6)) + list(range(10, c))

class HistGate(nn.Module):
    """FRONT_HIST_GATE=1. Learned per-Gaussian gate g = sigmoid(MLP([history instance feature, history logits, fresh lifter logits for this slot, age embedding])),
    x = g*hist + (1-g)*fresh for the scale/opacity/semantic logits and the instance feature (fresh feature = the frame-0 / fill prior = 0).
    Last layer zero-weight, bias logit(0.95): g = 0.95 for every input at start (close to the current behaviour)."""
    def __init__(self, inst_dim=128, adim=29, age_dim=16, hid=64, g0=0.95):
        super().__init__()
        self.pidx = _param_idx(adim); self.age = nn.Embedding(AGE_MAX + 1, age_dim)
        d = inst_dim + 2 * len(self.pidx) + age_dim
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hid), nn.GELU(), nn.Linear(hid, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.constant_(self.net[-1].bias, float(np.log(g0 / (1 - g0))))
    def forward(self, inst, anchors, fresh, age):
        x = torch.cat([inst, anchors[:, self.pidx] * 0.05, fresh[:, self.pidx] * 0.05, self.age(age.clamp(max=AGE_MAX))], -1)
        return torch.sigmoid(self.net(x))                                           # (G, 1)

class KeepScore(nn.Module):
    """FRONT_RESEED_FRAC=f. Learned 'keep' score per slot = MLP([instance feature, age embedding]) - a * age (a learnable, init 0.05, last layer zero-init:
    starts as 'oldest first', then learned). The f*G lowest-scoring history slots are replaced; a straight-through soft top-k (sigmoid around the
    selection threshold) carries the occupancy-loss gradient back to the score."""
    def __init__(self, inst_dim=128, age_dim=16, hid=64, a0=0.05, tau=0.5):
        super().__init__()
        self.age = nn.Embedding(AGE_MAX + 1, age_dim); self.a = nn.Parameter(torch.tensor(a0)); self.tau = tau
        d = inst_dim + age_dim
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hid), nn.GELU(), nn.Linear(hid, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, inst, age):
        return self.net(torch.cat([inst, self.age(age.clamp(max=AGE_MAX))], -1)).squeeze(-1) - self.a * age.float()   # (G,)
@MODELS.register_module()
class FrontDecoderStream(GaussianDecoderStream):
    """Official ego-motion warp of the previous Gaussians (+ fill of newly visible area from a prior), with the fill prior restricted to
    voxels inside the front frustum (so freed slots are re-used where the camera can see). Everything else is the official code."""
    def __init__(self, mask_path, **kw):
        super().__init__(**kw)
        m = torch.as_tensor(np.load(mask_path)).flatten()
        self.anchor_prior = self.anchor_prior[m].clone(); self.anchor_prior_mask = m
        # opt-in memory fixes (default OFF = upstream/B1/B2 path untouched, no extra parameters, history stays [anchor, feature])
        self.reseed_frac = float(os.environ.get("FRONT_RESEED_FRAC", "0") or 0); self.use_gate = os.environ.get("FRONT_HIST_GATE") == "1"
        self.track_age = self.reseed_frac > 0 or self.use_gate; self._age_in = None; self._age_out = None
        if self.use_gate: self.hist_gate = HistGate(self.embed_dims, self.anchor_prior.shape[1])
        if self.reseed_frac > 0: self.reseed_keep = KeepScore(self.embed_dims)

    def _memory_fix(self, anchors, inst, age, nv, metas):
        """anchors (G,c) / inst (G,d) / age (G,) after the warp + fill: slots [0,nv) are carried history, [nv,G) are fill. GATE: blend history logits toward the fresh
        lifter row of the same slot. RESEED: replace the f*G lowest 'keep'-score history slots by fresh lifter rows (+ zero feature), age 0, and move them to the END of
        the tensor and into metas fill_num so the refine layer treats them exactly like fill (full delta, no history damping)."""
        G = anchors.shape[0]; dev = anchors.device; is_hist = torch.arange(G, device=dev) < nv
        fresh = self._lifter.anchor[:G, :anchors.shape[1]].detach().to(anchors.dtype)       # frozen lifter anchors (same slot index), never trained
        if self.use_gate and nv > 0:
            g = self.hist_gate(inst, anchors, fresh, age); g = torch.where(is_hist[:, None], g, torch.ones_like(g))
            sel = torch.zeros(anchors.shape[1], device=dev); sel[self.hist_gate.pidx] = 1.0
            anchors = anchors + (1 - g) * sel * (fresh - anchors); inst = g * inst
        n_re = min(int(self.reseed_frac * G), int(nv))
        if self.reseed_frac > 0 and 0 < n_re < G:
            k = self.reseed_keep(inst, age); big = k.detach().max() + 1e4
            k = torch.where(is_hist, k, big.expand_as(k))                                    # fill slots are already fresh: never picked
            ks, order = torch.sort(k.detach()); hard = torch.zeros(G, device=dev); hard[order[:n_re]] = 1.0
            thr = 0.5 * (ks[n_re - 1] + ks[n_re]); soft = torch.sigmoid((thr - k) / self.reseed_keep.tau)
            m = (hard + soft - soft.detach())[:, None]                                       # forward value = hard 0/1; gradient = d soft
            anchors = (1 - m) * anchors + m * fresh; inst = (1 - m) * inst
            age = torch.where(hard.bool(), torch.zeros_like(age), age)
            key = hard * 2 + (~is_hist).float()                                              # order: kept history, fill, re-seeded
            idx = torch.sort(key, stable=True)[1]; anchors, inst, age = anchors[idx], inst[idx], age[idx]
            metas[0]['fill_num'] = metas[0]['fill_num'] + n_re
        return anchors, inst, age

    def warp_anchor(self, anchors, metas, instance_features=None):
        """Same as GaussianDecoderStream.warp_anchor except the fill fallback: upstream samples range(anchor_prior.shape[1]) (the feature dim, 28)
        when the filtered fill set is empty; here it samples from the number of priors, and the fill set falls back to the whole (front) prior."""
        lidar2global = torch.tensor(metas[0]['lidar2global'], dtype=anchors.dtype, device=anchors.device)
        B, F, N, _ = anchors.shape
        xyz = self.get_xyz(anchors)
        prev2cur = torch.matmul(torch.linalg.inv(lidar2global[F]), lidar2global[:F])[None, :, None]
        new_xyz = torch.matmul(prev2cur, torch.cat([xyz, torch.ones_like(xyz[..., :1])], dim=-1)[..., None])[..., :3, 0]
        new_xyz = (new_xyz - self.pc_range[:3]) / (self.pc_range[3:] - self.pc_range[:3])
        valid_mask = ((new_xyz > 1 - LOGIT_MAX) & (new_xyz < LOGIT_MAX)).all(-1)
        n_inrange_last = valid_mask[:, -1].detach().sum().item()          # = upstream's count for num_tofill (range-only validity)
        wedge_fill = os.environ.get("FRONT_WEDGE_FILL") == "1"
        if wedge_fill:   # FRONT_WEDGE_FILL=1 (opt-in): anchors whose warped voxel is outside the static front-wedge mask are invalid -> refilled from the wedge prior
            vox = (new_xyz.clamp(0, 1) * torch.tensor([200., 200., 16.], device=new_xyz.device)).floor().long()
            vox = torch.minimum(vox, torch.tensor([199, 199, 15], device=vox.device))
            flat = (vox[..., 0] * 200 + vox[..., 1]) * 16 + vox[..., 2]
            valid_mask = valid_mask & self.anchor_prior_mask.to(flat.device)[flat]
        anchors_warp = torch.cat([safe_inverse_sigmoid(new_xyz), anchors[..., 3:]], dim=-1)[valid_mask]
        instance_features_warp = instance_features[valid_mask]
        n_hist = anchors_warp.shape[0]
        if self.track_age:
            age_in = self._age_in
            age_warp = (age_in[valid_mask] + 1).long() if age_in is not None and age_in.shape == valid_mask.shape else torch.zeros(n_hist, dtype=torch.long, device=anchors.device)
        if os.environ.get("FRONT_HIST_CLAMP") == "1":   # opt-in safeguard (NOT in upstream): bound the recurrent scale / semantic logits of the history Gaussians
            sa = float(os.environ.get("FRONT_HIST_SCALE_ABS", "35")); sm = float(os.environ.get("FRONT_HIST_SEM_MAX", "30")); sn = float(os.environ.get("FRONT_HIST_SEM_MIN", "-30"))
            anchors_warp = torch.cat([anchors_warp[..., :3], anchors_warp[..., 3:6].clamp(-sa, sa), anchors_warp[..., 6:10], anchors_warp[..., 10:].clamp(sn, sm)], dim=-1)
        anchor_prior = self.anchor_prior
        with torch.no_grad():
            prior_xyz = self.get_xyz(anchor_prior)
            cur_xyz = torch.matmul(torch.linalg.inv(prev2cur[0, -1]), torch.concat([prior_xyz, torch.ones_like(prior_xyz[..., :1])], -1)[..., None])[..., :3, 0]
            mask = (cur_xyz[..., 0] < self.pc_range[0]) | (cur_xyz[..., 0] > self.pc_range[3]) | (cur_xyz[..., 1] < self.pc_range[1]) | (cur_xyz[..., 1] > self.pc_range[4])
            fill_anchor = anchor_prior[mask]
            num_tofill = self.num_anchor - valid_mask[:, -1].detach().sum().item()
            metas[0]['fill_num'] = num_tofill
            if num_tofill > 0:
                if fill_anchor.shape[0] == 0:
                    fill_anchor = anchor_prior            # fixed fallback: all priors (n_prior rows), never the feature dim
                if wedge_fill:
                    n_base = min(num_tofill, max(0, self.num_anchor - n_inrange_last))   # what upstream would fill (newly visible strip)
                    n_extra = num_tofill - n_base
                    parts = [fill_anchor[np.random.choice(fill_anchor.shape[0], n_base)]] if n_base > 0 else []
                    if n_extra > 0:   # slots freed by leaving the wedge: spread them over wedge prior voxels not already held by a surviving history Gaussian
                        nz = self.anchor_prior_mask.nonzero().flatten().to(flat.device)
                        occ = torch.zeros(self.anchor_prior_mask.numel(), dtype=torch.bool, device=flat.device); occ[flat[valid_mask]] = True
                        cand = (~occ[nz]).nonzero().flatten()
                        if cand.numel() < n_extra: cand = torch.arange(nz.numel(), device=flat.device)
                        pick = cand[torch.randperm(cand.numel(), device=cand.device)[:n_extra]]
                        if pick.numel() < n_extra: pick = cand[torch.randint(0, cand.numel(), (n_extra,), device=cand.device)]
                        parts.append(anchor_prior[pick])
                    fill_anchor = torch.cat(parts, dim=0)
                else:
                    fill_anchor = fill_anchor[np.random.choice(fill_anchor.shape[0], num_tofill)]
                anchors_warp = torch.cat([anchors_warp, fill_anchor], dim=0)
                instance_features_warp = torch.cat([instance_features_warp, self.instance_feature_prior.clone().repeat([num_tofill, 1])], dim=0)
        if self.track_age:
            age_warp = torch.cat([age_warp, torch.zeros(anchors_warp.shape[0] - n_hist, dtype=torch.long, device=anchors_warp.device)])
            anchors_warp, instance_features_warp, age_warp = self._memory_fix(anchors_warp, instance_features_warp, age_warp, n_hist, metas)
            self._age_out = age_warp.view(1, 1, -1)
        return anchors_warp.unsqueeze(0), instance_features_warp.unsqueeze(0)


def blackout_step(model, metas, label, history, set_head=True, mode="zero_feat"):
    """ONE 'camera covered' step = demo_v00.step_blackout (no images, backbone untouched, image evidence = zeros or the learned cam_missing vector). The ONE function used by the blackout
    eval (stream_eval_lib), the demo AND the FRONT_CAM_DROP training, so train and test feed the model the same thing. Keeps the slot-age element of the history when RESEED/GATE are on.
    metas = metas[0][i] (list of dict) like the normal forward; label = the frame's label (training: the real one -> loss; eval passes an all-empty dummy).
    set_head=True: set head.mask / head.box exactly like FrontSegmentor.forward (the eval sets its own mask and passes False)."""
    import demo_v00 as dm
    fd = getattr(model, "future_decoder", None); tracked = fd is not None and getattr(fd, "track_age", False)
    if set_head:
        m = metas[0]['front_mask']; model.head.mask = torch.as_tensor(m, device=label.device); model.head.box = None
        if CROP:
            if not hasattr(model, "_box"): model._box = crop_box()
            if m[model._box].sum() == m.sum(): model.head.box = model._box
    if tracked: fd._age_in = history[2] if len(history) > 2 else None; fd._age_out = None
    try: out = dm.step_blackout(model, metas, label, history, mode=mode)      # training keeps mode="zero_feat"; the eval/demo pass blackout_lib.blackout_mode() (default "memory")
    finally:
        age = fd._age_out if tracked else None
        if tracked: fd._age_in = None; fd._age_out = None
    if tracked:
        ha = out["history_anchor"]
        if age is None: age = torch.zeros(ha[0].shape[:-1], dtype=torch.long, device=ha[0].device)
        out["history_anchor"] = [ha[0], ha[1], age.detach()]
    return out
