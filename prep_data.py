#!/usr/bin/env python3
"""Data prep for V0.0 (runs inside the venv). Subcommands:
  fixpkl  PKL_IN PKL_OUT NUSC_ROOT        rewrite cam paths to NUSC_ROOT/samples/...; print scene stats
  subset  PKL_IN PKL_OUT N                keep first N scenes (sorted) -> non-official quick runs
  listfiles PKL NUSC_ROOT                 print needed cam files (relative 'samples/CAM_*/x.jpg'), one per line
  extract_cams NUSC_ROOT PKL TGZ...       stream tarballs, extract only the val cam images (parallel)
  extract_labels LABEL_DIR PKL OUT_DIR    pull val .npy labels out of *.tar.zst shards / manual zips
  check   NUSC_ROOT LABEL_DIR PKL         verify every val image + label exists"""
import os, pickle, sys, tarfile, subprocess, zipfile, glob, shutil
from concurrent.futures import ProcessPoolExecutor

def load(p):
    return pickle.load(open(p, "rb"))

def rel(p):                      # '.../samples/CAM_FRONT/x.jpg' -> 'samples/CAM_FRONT/x.jpg'
    i = p.find("samples/")
    return p[i:]

def cams(pkl):
    for sc, infos in load(pkl)["infos"].items():
        for inf in infos:
            for c in inf["cams"].values():
                yield rel(c["data_path"])

def labels_needed(pkl):
    return {os.path.basename(inf["lidar_path"]) + ".npy" for infos in load(pkl)["infos"].values() for inf in infos}

def _extract_one(args):
    tgz, want, root = args
    n = 0
    with tarfile.open(tgz, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = m.name[2:] if m.name.startswith("./") else m.name
            if name in want:
                m.name = name
                tf.extract(m, root); n += 1
    return os.path.basename(tgz), n

def main():
    c = sys.argv[1]
    if c == "fixpkl":
        pin, pout, root = sys.argv[2:5]
        d = load(pin); lens = []
        for sc, infos in d["infos"].items():
            lens.append(len(infos))
            for inf in infos:
                for cam in inf["cams"].values():
                    cam["data_path"] = os.path.join(root, rel(cam["data_path"]))
        pickle.dump(d, open(pout, "wb"))
        print(f"scenes={len(lens)} frames={sum(lens)} min_len={min(lens)} max_len={max(lens)}")
    elif c == "subset":
        pin, pout, n = sys.argv[2], sys.argv[3], int(sys.argv[4])
        d = load(pin); keep = sorted(d["infos"])[:n]
        d["infos"] = {k: d["infos"][k] for k in keep}
        pickle.dump(d, open(pout, "wb")); print("kept", len(keep), "scenes")
    elif c == "listfiles":
        print("\n".join(sorted(set(cams(sys.argv[2])))))
    elif c == "extract_cams":
        root, pkl, tgzs = sys.argv[2], sys.argv[3], sys.argv[4:]
        want = set(cams(pkl)); os.makedirs(root, exist_ok=True)
        todo = [f for f in want if not os.path.exists(os.path.join(root, f))]
        print(f"need {len(want)} images, {len(todo)} missing")
        if todo:
            todo = set(todo)
            with ProcessPoolExecutor(min(4, len(tgzs))) as ex:
                for name, n in ex.map(_extract_one, [(t, todo, root) for t in tgzs]):
                    print(f"  {name}: {n} extracted", flush=True)
    elif c == "extract_labels":
        src, pkl, out = sys.argv[2:5]
        want = labels_needed(pkl); os.makedirs(out, exist_ok=True)
        have = set(os.listdir(out)); got = 0
        for z in sorted(glob.glob(os.path.join(src, "*.tar.zst"))):
            if want <= have: break
            p = subprocess.Popen(["zstd", "-dc", z], stdout=subprocess.PIPE)
            with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
                for m in tf:
                    b = os.path.basename(m.name)
                    if m.isfile() and b in want and b not in have:
                        open(os.path.join(out, b), "wb").write(tf.extractfile(m).read()); have.add(b); got += 1
            p.stdout.close(); p.wait()
            print(" ", os.path.basename(z), "-> total", len(want & have), "/", len(want), flush=True)
        for z in sorted(glob.glob(os.path.join(src, "manual", "*.zip"))):
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    b = os.path.basename(n)
                    if b in want and b not in have:
                        open(os.path.join(out, b), "wb").write(zf.read(n)); have.add(b)
        print("labels:", len(want & have), "/", len(want))
    elif c == "check":
        root, lab, pkl = sys.argv[2:5]
        mi = [f for f in set(cams(pkl)) if not os.path.exists(os.path.join(root, f))]
        ml = [f for f in labels_needed(pkl) if not os.path.exists(os.path.join(lab, f))]
        print(f"missing images {len(mi)}, missing labels {len(ml)}")
        if mi or ml: sys.exit(1)
        import numpy as np
        a = np.load(os.path.join(lab, sorted(labels_needed(pkl))[0]))
        assert a.ndim == 2 and a.shape[1] == 4 and a[:, 3].max() <= 17 and a[:, :3].max() < 200, a.shape
        print("label sample ok", a.shape, "classes", sorted(set(a[:, 3].tolist())))
if __name__ == "__main__":
    main()
