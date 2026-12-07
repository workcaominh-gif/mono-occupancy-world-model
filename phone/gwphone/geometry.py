"""Constants, preprocessing and camera geometry (numpy). `frustum_mask` and the normalisation mirror front/front_lib.py and
upstream dataset_wrapper_nusc_occ.py (copied rather than imported: front_lib needs the cloned repo + mm packages)."""
import numpy as np

PC_MIN = np.array([-50.0, -50.0, -5.0])
PC_MAX = np.array([50.0, 50.0, 3.0])
VOXEL = 0.5
GRID = (200, 200, 16)
IMG_H, IMG_W = 448, 800
SCALE_RANGE = (0.08, 0.64)
SCALE_MULTIPLIER = 5.0
# FlashOcc-init run (FRONT_BGR=1): these "RGB" statistics are applied to a BGR image, no channel swap.
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def preprocess(raw_bgr):
    """(450,800,3) uint8 BGR (the cached 0.5x CAM_FRONT frame) -> (3,448,800) float32. ImageAug3D val: crop the top 2 rows."""
    h, w, _ = raw_bgr.shape
    assert w == IMG_W and h >= IMG_H, raw_bgr.shape
    x = raw_bgr[h - IMG_H:].astype(np.float32)
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def projection_matrix(lidar2img, img_aug_matrix):
    """lidar -> network-input pixels, in fp32 exactly like DeformableFeatureAggregation.prepare_metas."""
    ida = np.array(img_aug_matrix, np.float32)
    ida[:2, 2] = ida[:2, 3]
    ida[:2, 3] = 0.0
    return ida @ np.array(lidar2img, np.float32)


def voxel_centres():
    """(200*200*16, 3) fp32 voxel centres in the lidar frame, [x,y,z] index order (same order as head.gt_xyz)."""
    axes = [(np.arange(n, dtype=np.float32) * np.float32(VOXEL) + np.float32(0.5 * VOXEL) + np.float32(PC_MIN[i]))
            for i, n in enumerate(GRID)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def frustum_mask(lidar2img, img_aug_matrix, img_hw=(IMG_H, IMG_W)):
    """bool (200,200,16): voxel centre projects inside the image at depth > 0 (fp64, as front_lib.frustum_mask)."""
    ida = np.array(img_aug_matrix, np.float64)
    ida[:2, 2] = ida[:2, 3]
    ida[:2, 3] = 0.0
    P = ida @ np.array(lidar2img, np.float64)
    axes = [np.arange(n) * VOXEL + 0.5 * VOXEL + PC_MIN[i] for i, n in enumerate(GRID)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    p = g @ P[:, :3].T + P[:, 3]
    d = p[:, 2]
    u = p[:, 0] / np.clip(d, 1e-5, None) / img_hw[1]
    v = p[:, 1] / np.clip(d, 1e-5, None) / img_hw[0]
    return ((d > 1e-5) & (u > 0) & (u < 1) & (v > 0) & (v < 1)).reshape(GRID)
