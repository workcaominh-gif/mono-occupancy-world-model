"""6-camera training for the single-camera (CAM_FRONT) occupancy model. Same network, same weights (checkpoints stay loadable by the front-only
config/demo): every training sample is ONE (keyframe, camera) pair; the camera's own calibration, frustum mask and label masking are used, and
the learned Gaussian anchors are rigidly moved from the front wedge to that camera's wedge (rotation about the ego z axis by the camera yaw
relative to CAM_FRONT, pivoting at the front-camera centre and re-seated at the target camera centre). Nothing in front_lib / run_front is changed.
Registers: SixCamDataset (decodes JPEG on the fly), SixCamLifter, SixCamSegmentor. Plain helpers: SixSampler, cam_xf, rotate_anchor."""
import os, numpy as np, torch, cv2
from mmengine import MODELS
from dataset import OPENOCC_DATASET
from dataset.dataset_nusc_surroundocc import NuScenes_Scene_SurroundOcc_Dataset
from model.encoder.gaussian_encoder.utils import safe_sigmoid, safe_inverse_sigmoid
import front_lib
from front_lib import FrontLifter, FrontSegmentor

CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]   # cam_id = index here (0 = front)
PC_RANGE = (-50., -50., -5., 50., 50., 3.)

def cam_yaw_pos(cinfo):
    """(yaw of the optical axis in the lidar xy plane [rad], camera centre xy in lidar frame) from a pkl cam entry."""
    R = np.asarray(cinfo["sensor2lidar_rotation"], dtype=np.float64); t = np.asarray(cinfo["sensor2lidar_translation"], dtype=np.float64)
    f = R @ np.array([0., 0., 1.]); return float(np.arctan2(f[1], f[0])), t[:2].copy()

def cam_xf(info, cam):
    """float64 [cos d, sin d, pfx, pfy, pcx, pcy]: anchor xy' = Rz(d) (xy - p_front) + p_cam, d = yaw(cam) - yaw(CAM_FRONT). cam == CAM_FRONT -> identity."""
    yf, pf = cam_yaw_pos(info["cams"]["CAM_FRONT"]); yc, pc = cam_yaw_pos(info["cams"][cam]); d = yc - yf
    return np.array([np.cos(d), np.sin(d), pf[0], pf[1], pc[0], pc[1]], dtype=np.float64)

def _qmul(a, b):   # Hamilton product, wxyz
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]; w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], -1)

QUAT_MODE = "right_conj"   # verified numerically against get_rotation_matrix (sixcam_geom_check.py): Cov = R^T S^2 R turns by Rz iff R(q') = R(q) Rz^T, which is q' = q (x) conj(qz). Other modes kept for the check.

def rotate_anchor(a, xf, pc_range=PC_RANGE, quat_mode=None):
    """a: (..., C) anchors in the model layout [xyz(logit, normalised by pc_range) 3 | scale 3 | quat wxyz 4 | opacity | semantics | feat].
    Moves xyz as described in cam_xf and rotates the orientation by the same z rotation (the Gaussian turns with the wedge). Differentiable w.r.t. a."""
    pr = torch.as_tensor(pc_range, dtype=a.dtype, device=a.device); lo, rng = pr[:3], pr[3:] - pr[:3]
    xf = torch.as_tensor(xf, dtype=a.dtype, device=a.device)
    xyz = safe_sigmoid(a[..., :3]) * rng + lo
    c, s, pfx, pfy, pcx, pcy = [xf[i] for i in range(6)]
    x = xyz[..., 0] - pfx; y = xyz[..., 1] - pfy
    xyz2 = torch.stack([c * x - s * y + pcx, s * x + c * y + pcy, xyz[..., 2]], -1)
    d = torch.atan2(s, c); z = torch.zeros_like(d); qz = torch.stack([torch.cos(d / 2), z, z, torch.sin(d / 2)]).expand_as(a[..., 6:10])
    q = a[..., 6:10]; qm = quat_mode or QUAT_MODE; cj = torch.tensor([1., -1., -1., -1.], dtype=a.dtype, device=a.device)
    q2 = {"left": lambda: _qmul(qz, q), "right": lambda: _qmul(q, qz), "right_conj": lambda: _qmul(q, qz * cj), "left_conj": lambda: _qmul(qz * cj, q)}[qm]()
    return torch.cat([safe_inverse_sigmoid((xyz2 - lo) / rng), a[..., 3:6], q2, a[..., 10:]], -1)

@MODELS.register_module()
class SixCamLifter(FrontLifter):
    """FrontLifter whose learned anchors are moved to the sample's camera wedge (cam_xf set per step by SixCamSegmentor; None = front, untouched)."""
    cam_xf = None
    def forward(self, mlvl_img_feats):
        anchor = super().forward(mlvl_img_feats)
        return anchor if self.cam_xf is None else rotate_anchor(anchor, self.cam_xf)

@MODELS.register_module()
class SixCamSegmentor(FrontSegmentor):
    def forward(self, imgs=None, metas=None, **kw):
        m = metas[0] if isinstance(metas[0], dict) else None
        xf = m.get("cam_xf") if m is not None else None
        self.lifter.cam_xf = None if (xf is None or m.get("cam_id", 0) == 0) else torch.as_tensor(xf, dtype=torch.float32, device=imgs.device)
        return super().forward(imgs=imgs, metas=metas, **kw)

@OPENOCC_DATASET.register_module()
class SixCamDataset(NuScenes_Scene_SurroundOcc_Dataset):
    """One (keyframe, camera) pair per item. item index = frame * len(cams) + k. The pkl must hold all 6 cams with image paths pointing at real files
    (sixcam_prep.py fixpkl6). The image is decoded and resized exactly like build_cache.py (cv2.imread UNCHANGED -> cv2.resize INTER_LINEAR, BGR) and
    lidar2img is pre-multiplied by diag(s,s,1,1) exactly like front_lib.install_cache, so with cams=[0] the output equals the cached front path."""
    def __init__(self, cams=(0, 1, 2, 3, 4, 5), scale=0.5, **kw):
        super().__init__(**kw); self.cams = [int(c) for c in cams]; self.scale = float(scale)
        self.S = np.diag([self.scale, self.scale, 1., 1.]); self.H = int(round(900 * self.scale)); self.W = int(round(1600 * self.scale))
        self.n_frames = super().__len__()
    def __len__(self): return self.n_frames * len(self.cams)
    def __getitem__(self, index):
        cv2.setNumThreads(1)
        fi, k = divmod(int(index), len(self.cams)); ci = self.cams[k]; name = CAMS[ci]
        scene = self.scene_name_table[fi]; info = self.nusc_infos[scene][self.scene_idx_table[fi]]
        di = self.get_data_info(info); j = list(info["cams"].keys()).index(name)
        im = cv2.imread(di["img_filename"][j], cv2.IMREAD_UNCHANGED); assert im is not None and im.shape[:2] == (900, 1600), di["img_filename"][j]
        im = cv2.resize(im, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        imgs = im.astype(np.float32)[None, None]
        label_idx = np.load(os.path.join("data/surroundocc", di["pts_filename"].split("/")[-1] + ".npy"))
        occ = np.ones(self.grid_size_occ, dtype=np.int64) * self.empty_idx
        occ[label_idx[:, 0], label_idx[:, 1], label_idx[:, 2]] = label_idx[:, 3]
        metas = {"scene_name": scene, "lidar2img": [[self.S @ di["lidar2img"][j]]], "lidar2global": [di["lidar2global"]],
                 "cam_id": ci, "cam_name": name, "cam_xf": cam_xf(info, name), "sample_idx": di["sample_idx"]}
        return imgs, metas, occ[None]

class SixSampler:
    """Per-rank sampler over (frame, camera) items of a SixCamDataset with all 6 cams. One 'pass' = every frame once with CAM_FRONT (exactly 1/3 of the
    samples) + two OTHER cameras drawn uniformly without replacement from the 5 (each side camera 2/15 of the samples), all shuffled. Same seed on every
    rank -> disjoint shards (rank r takes items r::W). set_epoch(epoch, step): items whose global position (step + p) falls in the last
    `front_last` samples of the run (of `total`) become CAM_FRONT-only (frame order unchanged)."""
    def __init__(self, n_frames, W=1, rank=0, seed=0, total=0, front_last=0, ncam=6):
        self.n, self.W, self.rank, self.seed, self.total, self.front_last, self.ncam = n_frames, W, rank, seed, total, front_last, ncam
        self.epoch = 0; self.step0 = 0; self.per_rank = (3 * n_frames) // W
    def set_epoch(self, epoch, step=0): self.epoch = epoch; self.step0 = step
    def __len__(self): return self.per_rank
    def items(self):
        rs = np.random.RandomState(self.seed * 100003 + self.epoch); f = np.arange(self.n)
        c1 = rs.randint(1, self.ncam, self.n); c2 = 1 + (c1 - 1 + rs.randint(1, self.ncam - 1, self.n)) % (self.ncam - 1)   # two distinct side cams in 1..5
        fr = np.concatenate([f, f, f]); cm = np.concatenate([np.zeros(self.n, np.int64), c1, c2]); p = rs.permutation(len(fr)); fr, cm = fr[p], cm[p]
        n = self.per_rank * self.W; fr, cm = fr[:n], cm[:n]
        if self.front_last and self.total:
            g = self.step0 + np.arange(n); cm = np.where(g >= self.total - self.front_last, 0, cm)
        return fr, cm
    def __iter__(self):
        fr, cm = self.items(); idx = (fr * self.ncam + cm)[self.rank::self.W]
        return iter(idx.tolist())
