"""Combine baseline + fine-tune evals into eval.json. usage: stageA_dyn_report.py OUT_DIR   (expects base20.json base150.json new20.json new150.json inside OUT_DIR/evals)"""
import sys, json, os
D = sys.argv[1]; E = D + "/evals"; L = lambda n: json.load(open(f"{E}/{n}.json")) if os.path.exists(f"{E}/{n}.json") else None
def row(r): return None if r is None else {k: r[k] for k in ("mIoU", "IoU", "dyn_mIoU", "dyn_iou", "dyn_recall", "dyn_recall_cls", "dyn_recall_occ", "dyn_pred_over_gt", "dyn_gt_vox", "dyn_pred_vox", "frames")}
out = {}
for s in ("20", "150"):
    b, n = L("base" + s), L("new" + s)
    out[s] = dict(baseline=row(b), finetune=row(n))
    if b and n:
        out[s]["dyn_mIoU_delta_pts"] = 100 * (n["dyn_mIoU"] - b["dyn_mIoU"]); out[s]["mIoU_delta_pts"] = 100 * (n["mIoU"] - b["mIoU"])
        out[s]["pass"] = bool(n["dyn_mIoU"] > b["dyn_mIoU"] and 100 * (b["mIoU"] - n["mIoU"]) <= 0.3)
out["pass_both"] = all(out[s].get("pass") for s in ("20", "150"))
json.dump(out, open(D + "/eval.json", "w"), indent=1); print(json.dumps({s: {k: v for k, v in out[s].items() if k.endswith("pts") or k == "pass"} for s in ("20", "150")}), out["pass_both"])
