#!/usr/bin/env python3
"""Front-camera data prep (runs in the venv, python -I). Subcommands:
  extract_front NUSC_ROOT TGZ_GLOB_DIR PKL...   stream the 10 keyframe tgz, keep ONLY samples/CAM_FRONT jpgs of the keyframes in PKL(s)
                                                 (one process per tarball, ~1/6 of the all-camera size)
  fixpkl PKL_IN PKL_OUT NUSC_ROOT               rewrite cam paths to NUSC_ROOT/samples/...
  labels LABEL_DIR OUT_DIR PKL...               pull the .npy SurroundOcc labels of all keyframes in PKL(s) from the *.tar.zst shards
  check NUSC_ROOT LABEL_DIR PKL...              verify CAM_FRONT image + label exist for every keyframe"""
import os, pickle, sys, tarfile, glob, subprocess
from concurrent.futures import ProcessPoolExecutor

def load(p): return pickle.load(open(p, "rb"))
def rel(p): return p[p.find("samples/"):]

def front_files(pkls):
    s = set()
    for p in pkls:
        for infos in load(p)["infos"].values():
            for inf in infos: s.add(rel(inf["cams"]["CAM_FRONT"]["data_path"]))
    return s

def labels_needed(pkls):
    return {os.path.basename(inf["lidar_path"]) + ".npy" for p in pkls for infos in load(p)["infos"].values() for inf in infos}

def _one(a):
    tgz, want, root = a
    n = 0
    with tarfile.open(tgz, "r|gz") as tf:
        for m in tf:
            if not m.isfile(): continue
            name = m.name[2:] if m.name.startswith("./") else m.name
            if name in want:
                m.name = name; tf.extract(m, root); n += 1
    return os.path.basename(tgz), n

def main():
    c = sys.argv[1]
    if c == "extract_front":
        root, rawdir, pkls = sys.argv[2], sys.argv[3], sys.argv[4:]
        want = front_files(pkls); os.makedirs(root, exist_ok=True)
        todo = {f for f in want if not os.path.exists(os.path.join(root, f))}
        print(f"need {len(want)} CAM_FRONT images, {len(todo)} missing", flush=True)
        tg = sorted(glob.glob(os.path.join(rawdir, "v1.0-trainval[0-9][0-9]_keyframes.tgz")))
        if todo:
            with ProcessPoolExecutor(len(tg)) as ex:
                for name, n in ex.map(_one, [(t, todo, root) for t in tg]): print(" ", name, n, flush=True)
    elif c == "fixpkl":
        pin, pout, root = sys.argv[2:5]
        d = load(pin)
        for infos in d["infos"].values():
            for inf in infos:
                inf["cams"] = {"CAM_FRONT": inf["cams"]["CAM_FRONT"]}
                inf["cams"]["CAM_FRONT"]["data_path"] = os.path.join(root, rel(inf["cams"]["CAM_FRONT"]["data_path"]))
        pickle.dump(d, open(pout, "wb"))
        print(pout, sum(len(v) for v in d["infos"].values()), "frames", len(d["infos"]), "scenes")
    elif c == "labels":
        src, out, pkls = sys.argv[2], sys.argv[3], sys.argv[4:]
        want = labels_needed(pkls); os.makedirs(out, exist_ok=True); have = set(os.listdir(out))
        for z in sorted(glob.glob(os.path.join(src, "*.tar.zst"))):
            if want <= have: break
            p = subprocess.Popen(["zstd", "-dc", z], stdout=subprocess.PIPE)
            with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
                for m in tf:
                    b = os.path.basename(m.name)
                    if m.isfile() and b in want and b not in have:
                        open(os.path.join(out, b), "wb").write(tf.extractfile(m).read()); have.add(b)
            p.stdout.close(); p.wait(); print(" ", os.path.basename(z), len(want & have), "/", len(want), flush=True)
        print("labels", len(want & have), "/", len(want))
    elif c == "check":
        root, lab, pkls = sys.argv[2], sys.argv[3], sys.argv[4:]
        mi = [f for f in front_files(pkls) if not os.path.exists(os.path.join(root, f))]
        ml = [f for f in labels_needed(pkls) if not os.path.exists(os.path.join(lab, f))]
        print(f"missing front images {len(mi)}, labels {len(ml)}"); sys.exit(1 if (mi or ml) else 0)
if __name__ == "__main__": main()
