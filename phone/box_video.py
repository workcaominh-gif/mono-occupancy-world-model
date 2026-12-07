"""Runs ON THE CUDA BOX (venv_gw, CPU only): export the CAM_FRONT video of nuScenes-mini val scenes for the phone demo.

  python -I box_video.py /content/data/nuscenes_mini OUT_DIR

Per scene OUT_DIR/<scene>/NNNN.jpg: every CAM_FRONT frame (keyframes + sweeps, ~12 Hz), resized 1600x900 -> 800x450 with
cv2 INTER_LINEAR like the training cache, and meta.json with timestamps and ONE fixed calibration per scene:
lidar2img = diag(.5,.5,1,1) @ K @ inv(cam2ego) @ lidar2ego (the zero-time-offset formula front/fps12.py uses for sweeps),
which is how a car with a fixed camera would run. The four scenes are in the val split (never trained on).
nuScenes data is licensed for non-commercial use."""
import json
import os
import sys

import cv2
import numpy as np
from pyquaternion import Quaternion

SCENES = ("scene-0103", "scene-0553", "scene-0796", "scene-0916")
cv2.setNumThreads(2)
root, out = sys.argv[1], sys.argv[2]


def table(name):
    return json.load(open(os.path.join(root, "v1.0-mini", name + ".json")))


def transform(rec):
    m = np.eye(4)
    m[:3, :3] = Quaternion(rec["rotation"]).rotation_matrix
    m[:3, 3] = rec["translation"]
    return m


scenes = {s["token"]: s for s in table("scene")}
samples = {s["token"]: scenes[s["scene_token"]]["name"] for s in table("sample")}
sensors = {s["token"]: s["channel"] for s in table("sensor")}
calib = {c["token"]: c for c in table("calibrated_sensor")}
frames = {n: [] for n in SCENES}
lidar_calib = {}
for d in table("sample_data"):
    channel = sensors[calib[d["calibrated_sensor_token"]]["sensor_token"]]
    name = samples[d["sample_token"]]
    if name not in frames:
        continue
    if channel == "LIDAR_TOP":
        lidar_calib[name] = calib[d["calibrated_sensor_token"]]
    elif channel == "CAM_FRONT" and os.path.exists(os.path.join(root, d["filename"])):
        frames[name].append(d)
desc = {s["name"]: s["description"] for s in scenes.values()}
total = 0
for name in SCENES:
    fs = sorted(frames[name], key=lambda d: d["timestamp"])
    cs = calib[fs[0]["calibrated_sensor_token"]]
    assert all(f["calibrated_sensor_token"] == fs[0]["calibrated_sensor_token"] for f in fs)
    K = np.eye(4)
    K[:3, :3] = cs["camera_intrinsic"]
    lidar2img = np.diag([0.5, 0.5, 1.0, 1.0]) @ K @ np.linalg.inv(transform(cs)) @ transform(lidar_calib[name])
    os.makedirs(os.path.join(out, name), exist_ok=True)
    times = []
    for i, f in enumerate(fs):
        im = cv2.imread(os.path.join(root, f["filename"]), cv2.IMREAD_UNCHANGED)
        assert im.shape == (900, 1600, 3), f["filename"]
        small = cv2.resize(im, (800, 450), interpolation=cv2.INTER_LINEAR)
        path = os.path.join(out, name, f"{i:04d}.jpg")
        cv2.imwrite(path, small, [cv2.IMWRITE_JPEG_QUALITY, 92])
        total += os.path.getsize(path)
        times.append(round((f["timestamp"] - fs[0]["timestamp"]) / 1e6, 4))
    json.dump(dict(name=name, description=desc[name], times=times, lidar2img=lidar2img.tolist()),
              open(os.path.join(out, name, "meta.json"), "w"))
    print(name, len(fs), "frames", times[-1], "s")
print("total", round(total / 1e6, 1), "MB")
