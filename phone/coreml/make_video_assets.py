"""Put the exported video clips (box_video.py -> data/video_ex/video) into the app bundle with their calibration.

  .venv/bin/python coreml/make_video_assets.py [--clips scene-0103 ...]

Writes ios/Resources/Video/{clips.json, <scene>/NNNN.jpg} (git-ignored). Run after make_app_assets.py, which clears
ios/Resources."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gwphone import geometry as G                          # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=str(ROOT / "data/video_ex/video"))
    p.add_argument("--clips", nargs="*", default=None)
    a = p.parse_args()
    source = Path(a.source)
    out = ROOT / "ios/Resources/Video"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    ida = np.eye(4)
    ida[1, 3] = -(450 - G.IMG_H)                           # the same top crop as training (img_aug_matrix of the dumps)
    clips = []
    for folder in sorted(source.glob("scene-*")):
        if a.clips and folder.name not in a.clips:
            continue
        meta = json.load(open(folder / "meta.json"))
        l2i = np.array(meta["lidar2img"], np.float64)
        shift = ida.copy()
        shift[:2, 2], shift[:2, 3] = ida[:2, 3], 0
        proj = G.projection_matrix(l2i, ida)
        clips.append(dict(name=meta["name"], description=meta["description"], times=meta["times"],
                          proj=[float(v) for v in proj.reshape(-1)], projDouble=(shift @ l2i).reshape(-1).tolist()))
        (out / folder.name).mkdir()
        for i in range(len(meta["times"])):
            shutil.copy(folder / f"{i:04d}.jpg", out / folder.name / f"{i:04d}.jpg")
        print(folder.name, len(meta["times"]), "frames, wedge voxels", int(G.frustum_mask(l2i, ida).sum()))
    json.dump(clips, open(out / "clips.json", "w"))


if __name__ == "__main__":
    main()
