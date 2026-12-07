#!/usr/bin/env python3
"""6-camera prep (venv python -I). Subcommands:
  fixpkl6 PKL_IN PKL_OUT FRONT_ROOT SIDE_ROOT   slim the temporal infos (only the fields the dataset reads) and point every cam image at a real file:
                                                 CAM_FRONT -> FRONT_ROOT/samples/CAM_FRONT/..., the other 5 -> SIDE_ROOT/samples/CAM_X/...
  check PKL                                      every referenced image exists and is non-empty (counts per camera)
  decode PKL N                                   decode N random images per camera (full cv2 decode, shape 900x1600)"""
import os, sys, pickle, random
def load(p): return pickle.load(open(p, "rb"))
KEEP = ["lidar_path", "token", "lidar2ego_translation", "lidar2ego_rotation", "ego2global_translation", "ego2global_rotation", "timestamp"]
CAMKEEP = ["data_path", "type", "sensor2lidar_rotation", "sensor2lidar_translation", "cam_intrinsic"]
def main():
    c = sys.argv[1]
    if c == "fixpkl6":
        pin, pout, froot, sroot = sys.argv[2:6]; d = load(pin); out = {}
        for sc, infos in d["infos"].items():
            L = []
            for inf in infos:
                n = {k: inf[k] for k in KEEP}; n["sweeps"] = []; n["cams"] = {}
                for cn, ci in inf["cams"].items():
                    e = {k: ci[k] for k in CAMKEEP}; rel = ci["data_path"][ci["data_path"].find("samples/"):]
                    e["data_path"] = os.path.join(froot if cn == "CAM_FRONT" else sroot, rel); n["cams"][cn] = e
                L.append(n)
            out[sc] = L
        pickle.dump({"infos": out, "metadata": d.get("metadata", {})}, open(pout, "wb"))
        print(pout, sum(len(v) for v in out.values()), "frames", len(out), "scenes")
    elif c == "check":
        d = load(sys.argv[2]); cnt = {}; bad = []
        for infos in d["infos"].values():
            for inf in infos:
                for cn, ci in inf["cams"].items():
                    cnt[cn] = cnt.get(cn, 0) + 1
                    try:
                        if os.path.getsize(ci["data_path"]) < 1000: bad.append(ci["data_path"])
                    except OSError: bad.append(ci["data_path"])
        print("per camera:", cnt, "missing/empty:", len(bad), bad[:3]); sys.exit(1 if bad else 0)
    elif c == "decode":
        import cv2; d = load(sys.argv[2]); n = int(sys.argv[3]); random.seed(0); by = {}
        for infos in d["infos"].values():
            for inf in infos:
                for cn, ci in inf["cams"].items(): by.setdefault(cn, []).append(ci["data_path"])
        for cn, ps in by.items():
            bad = [p for p in random.sample(ps, min(n, len(ps))) if (cv2.imread(p) is None or cv2.imread(p).shape != (900, 1600, 3))]
            print(cn, "decoded", min(n, len(ps)), "bad", len(bad), bad[:2])
if __name__ == "__main__": main()
