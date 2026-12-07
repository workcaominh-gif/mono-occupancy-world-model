"""Gate: the pure-PyTorch model against the CUDA model's dumps.

  python check_equivalence.py [--frames 0 1 2 3 4] [--winner dump|min] [--device cpu|mps] [--layers]

--winner dump  replays the hash winners recorded from the CUDA run (exact replica of that run).
--winner min   the deterministic rule used for deployment.
Prints per-frame max/mean logit error and argmax agreement on the front-wedge voxels; --layers adds per-layer errors."""
import argparse
import json
import time

import numpy as np
import torch

from gwphone import data, model as M
from gwphone.geometry import frustum_mask


def rel(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    d = np.abs(a - b)
    return float(d.max()), float(d.max() / max(np.abs(b).max(), 1e-12)), float(d.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, nargs="*", default=None)
    p.add_argument("--winner", choices=("dump", "min"), default="dump")
    p.add_argument("--device", default="cpu")
    p.add_argument("--layers", action="store_true")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--out", default="")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    net = M.load(data.CHECKPOINT).to(a.device)
    info = data.info()
    frames = a.frames if a.frames is not None else list(range(len(info["ids"])))
    rows, conf_ref, conf_us = [], data.Confusion(), data.Confusion()
    for k in frames:
        d = data.frame(k)
        img, proj, mask = data.inputs(d, a.device)
        winners = None
        if a.winner == "dump":
            winners = [torch.from_numpy(w.astype(np.int64)).to(a.device) for w in d["winners"]]
        trace = {} if a.layers else None
        t0 = time.time()
        with torch.no_grad():
            logits, anchors = net(img, proj, mask, winners=winners, trace=trace, all_layers="logits" in d)
        dt = time.time() - t0
        pred = logits[-1].argmax(1).cpu().numpy().astype(np.uint8)
        ref = d["argmax_fp32"]
        lab = d["label"][d["mask"]]
        conf_ref.add(ref, lab)
        conf_us.add(pred, lab)
        r = dict(frame=k, seconds=round(dt, 1), argmax_agree=float((pred == ref).mean()), differing_voxels=int((pred != ref).sum()))
        assert np.array_equal(d["mask"], frustum_mask(d["lidar2img"], d["img_aug_matrix"]))
        if "imgs" in d:
            r["input_max_err"] = float(np.abs(img[0].cpu().numpy() - d["imgs"]).max())
            ours = np.stack([x.T.cpu().numpy() for x in logits])               # (2,18,M)
            r["logit_max_abs"], r["logit_max_rel"], r["logit_mean_abs"] = rel(ours, d["logits"])
            anc = np.stack([x.cpu().numpy() for x in anchors])
            ref_anc = d["anchors"][[2, 3]].reshape(anc.shape)
            r["anchor_max_abs"] = float(np.abs(anc - ref_anc).max())
        if trace is not None:
            layers = {}
            for name, t in trace.items():
                if name in d:
                    t = t.cpu().numpy()
                    ref_t = d[name].reshape(t.shape)
                    layers[name] = rel(t, ref_t)
            r["layers"] = layers
            for name, v in layers.items():
                print(f"   {name:20s} max_abs {v[0]:.3e}  rel_to_max {v[1]:.3e}  mean_abs {v[2]:.3e}")
        rows.append(r)
        print(json.dumps({x: y for x, y in r.items() if x != "layers"}), flush=True)
    summary = dict(winner=a.winner, device=a.device, frames=len(rows),
                   argmax_agree_min=min(r["argmax_agree"] for r in rows),
                   argmax_agree_mean=float(np.mean([r["argmax_agree"] for r in rows])),
                   logit_max_abs=max((r["logit_max_abs"] for r in rows if "logit_max_abs" in r), default=None),
                   cuda_metrics=conf_ref.scores(), replica_metrics=conf_us.scores())
    print("SUMMARY", json.dumps(summary))
    if a.out:
        json.dump(dict(summary=summary, frames=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
