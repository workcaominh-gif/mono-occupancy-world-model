"""12 Hz (full camera rate) inputs for the front-camera demos.
nuScenes keyframes (the only frames with labels) are 2 Hz; CAM_FRONT itself runs at 12 Hz. The trainval download has no sweeps, but nuScenes-MINI
has every sweep, and four mini scenes are in OUR val split (scene-0103, 0553, 0796, 0916), so the model never trained on them.

What this module does (no torch needed except the Frames12 dataset which only returns numpy):
  * install_onthefly(): the exact equivalent of front_lib.install_cache for single images -- cv2 INTER_LINEAR resize 1600x900 -> 800x450 (BGR, like the
    uint8 cache built by build_cache.py) and lidar2img premultiplied by diag(.5,.5,1,1). Both the 2 Hz and the 12 Hz demo paths use it, so they
    give the same input as training/eval (NOTE: before this fix demo_front.py read full-resolution JPEGs with the cached config, a 2x scale mismatch).
  * build_frames(): per scene, every CAM_FRONT sample_data (keyframes + sweeps) in time order. Keyframes reuse the info dict of our val pkl (identical to
    the 2 Hz path). Sweeps get a virtual lidar frame = the ego pose at the CAMERA timestamp composed with the scene's fixed lidar-to-ego calibration, and
    sensor2lidar = inv(lidar2ego) @ cam2ego (the nuScenes create_data formula with zero time offset), so get_data_info() builds lidar2img /
    lidar2global exactly as for keyframes.
  * Frames12: a stand-in for the dataset object the wrappers read, returning (imgs, metas, occ) for frame j in the same format as the real datasets
    (single-frame format for stage A, stream format with F=1 for stage B); occ is zeros (labels exist at keyframes only and are loaded separately).
"""
import json, os
import numpy as np
import cv2

SCALE = 0.5
MINI_ROOT = os.environ.get("NUSC_MINI_ROOT", "/content/data/nuscenes_mini")
MINI_VER = "v1.0-mini"


_CUR = {"scale": SCALE}


def _imread(fn, flag="unchanged"):
    sc = _CUR["scale"]
    im = cv2.imread(fn, cv2.IMREAD_UNCHANGED)
    assert im is not None and im.shape[:2] == (900, 1600), fn
    return im if sc == 1.0 else cv2.resize(im, (int(round(1600 * sc)), int(round(900 * sc))), interpolation=cv2.INTER_LINEAR)


def install_onthefly(scale=SCALE):
    """scale 0.5 for the cached-style configs (resize_lim [1,1]); scale 1.0 = leave the images alone (configs that resize inside the wrapper)."""
    import dataset.dataset_nusc_surroundocc as d1, dataset.dataset_nusc_surroundocc_stream as d2
    _CUR["scale"] = scale
    for mod, cls in ((d1, d1.NuScenes_Scene_SurroundOcc_Dataset), (d2, d2.NuScenes_Scene_SurroundOcc_Dataset_Stream)):
        mod.imread = _imread
        if getattr(cls, "_onthefly", False):
            continue
        orig = cls.get_data_info

        def gdi(self, info, _o=orig):
            r = _o(self, info); S = np.diag([_CUR["scale"], _CUR["scale"], 1., 1.]); r["lidar2img"] = [S @ m for m in r["lidar2img"]]; return r
        cls.get_data_info = gdi; cls._onthefly = True
    return _imread


def _T(rot, tr):
    from pyquaternion import Quaternion
    m = np.eye(4); m[:3, :3] = Quaternion(rot).rotation_matrix; m[:3, 3] = tr; return m


class _Tables:
    def __init__(self, root=MINI_ROOT, ver=MINI_VER):
        self.root = root
        ld = lambda n: json.load(open(os.path.join(root, ver, n + ".json")))
        self.scene = {s["name"]: s for s in ld("scene")}
        self.sample = {s["token"]: s for s in ld("sample")}
        self.sd = {s["token"]: s for s in ld("sample_data")}
        self.pose = {p["token"]: p for p in ld("ego_pose")}
        self.cs = {c["token"]: c for c in ld("calibrated_sensor")}
        self.chan = {}                                  # (sample_token, channel) -> sample_data token  (from the file path: samples|sweeps/<CHANNEL>/...)
        for k, v in self.sd.items():
            if v["is_key_frame"]: self.chan[(v["sample_token"], v["filename"].split("/")[1])] = k


def mini_val_scenes(val_infos, root=MINI_ROOT):
    """Mini scene names that are in our val pkl (val_infos: dict scene -> list of infos)."""
    t = _Tables(root)
    return sorted(n for n in t.scene if n in val_infos)


def build_frames(scene_name, key_infos, root=MINI_ROOT, repo_cwd=None):
    """List of dicts (time order): path, ts, is_key, info, token. key_infos: list of the scene's val-pkl infos (keyframes, our pipeline's)."""
    t = _Tables(root)
    sc = t.scene[scene_name]
    by_tok = {i["token"]: i for i in key_infos}
    first = t.sample[sc["first_sample_token"]]
    sd = t.sd[t.chan[(first["token"], "CAM_FRONT")]]
    lid = t.sd[t.chan[(first["token"], "LIDAR_TOP")]]
    cs_l = t.cs[lid["calibrated_sensor_token"]]
    l2e = _T(cs_l["rotation"], cs_l["translation"])
    frames = []
    while True:
        cs_c = t.cs[sd["calibrated_sensor_token"]]; pose = t.pose[sd["ego_pose_token"]]
        if sd["is_key_frame"]:
            info = by_tok[sd["sample_token"]]
            # self-check: our formula for the lidar-time pose must reproduce the pkl's sensor2lidar
            ls = t.sd[t.chan[(sd["sample_token"], "LIDAR_TOP")]]
            lp = t.pose[ls["ego_pose_token"]]
            c2l = np.linalg.inv(_T(lp["rotation"], lp["translation"]) @ l2e) @ (_T(pose["rotation"], pose["translation"]) @ _T(cs_c["rotation"], cs_c["translation"]))
            cam = info["cams"]["CAM_FRONT"]
            err = max(np.abs(c2l[:3, :3] - cam["sensor2lidar_rotation"]).max(), np.abs(c2l[:3, 3] - cam["sensor2lidar_translation"]).max())
            assert err < 1e-4, "sensor2lidar mismatch for %s: %g" % (sd["token"], err)
            frames.append(dict(path=cam["data_path"], ts=sd["timestamp"], is_key=True, info=info, token=sd["token"], c2l_err=float(err)))
        else:
            c2l = np.linalg.inv(l2e) @ _T(cs_c["rotation"], cs_c["translation"])
            info = dict(token=sd["token"], lidar_path=None, sweeps=[],
                        lidar2ego_translation=cs_l["translation"], lidar2ego_rotation=cs_l["rotation"],
                        ego2global_translation=pose["translation"], ego2global_rotation=pose["rotation"],
                        cams={"CAM_FRONT": dict(data_path=os.path.join(root, sd["filename"]), sensor2lidar_rotation=c2l[:3, :3].copy(),
                                                sensor2lidar_translation=c2l[:3, 3].copy(), cam_intrinsic=np.array(cs_c["camera_intrinsic"]))})
            frames.append(dict(path=os.path.join(root, sd["filename"]), ts=sd["timestamp"], is_key=False, info=info, token=sd["token"]))
        if not sd["next"]:
            break
        sd = t.sd[sd["next"]]
    return frames


class Frames12:
    """Stand-in for the dataset the wrappers read. __getitem__(j) -> (imgs (1,1,H,W,3) float32 BGR, metas, occ zeros)."""
    def __init__(self, ds, frames, stage, scene):
        self.ds, self.frames, self.stage, self.scene = ds, frames, stage, scene
        self.imread = _imread

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, j):
        fr = self.frames[j]
        di = self.ds.get_data_info(fr["info"])                       # patched: lidar2img premultiplied by diag(.5,.5,1,1)
        img = self.imread(di["img_filename"][0]).astype(np.float32)[None, None]
        occ = np.zeros((1, 200, 200, 16), np.int64)
        metas = {"scene_name": self.scene, "lidar2img": [di["lidar2img"]], "lidar2global": [di["lidar2global"]]}
        if self.stage == "B":
            return img, [[{"scene_name": self.scene, "lidar2img": [di["lidar2img"]]}]], occ
        return img, metas, occ
