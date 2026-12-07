#!/usr/bin/env python3
"""Parse a GaussianWorld eval.py log into a metrics JSON next to the paper's numbers.
usage: make_metrics_json.py LOG OUT_JSON MODE [key=value ...]"""
import ast, json, os, re, sys
log, out, mode = sys.argv[1:4]
extra = dict(a.split("=", 1) for a in sys.argv[4:])
here = os.path.dirname(os.path.abspath(__file__))
paper = json.load(open(os.path.join(here, "paper_numbers.json")))
lines = open(log, errors="replace").read().splitlines()
idx = max(i for i, l in enumerate(lines) if "Current val iou of sem is" in l)
raw = re.search(r"(\[\[.*\]\])", lines[idx - 1]).group(1)
sem = ast.literal_eval(raw)[-1]                      # 18 class IoUs (fractions), last returned layer
geo = ast.literal_eval(re.search(r"geo is (\[.*\])", "\n".join(lines[idx:idx + 2])).group(1))[-1]
per = [round(100 * v, 2) for v in sem[1:17]]
miou = round(sum(per) / 16, 2)
ref_key = "GaussianFormer_B_single_frame" if mode in ("base", "smoke") else "GaussianWorld_streaming"
ref = paper["table1_arxiv_html"][ref_key]
tgt = paper["match_targets"]["base" if mode in ("base", "smoke") else "stream"]
full = extra.get("protocol") == "official_full"
res = {
    "mode": mode, "extra": extra,
    "ours": {"mIoU": miou, "IoU": round(100 * geo, 2), "per_class": dict(zip(paper["classes"], per))},
    "paper_table1": {"ref": ref_key, "mIoU": ref["mIoU"], "IoU": ref["IoU"],
                     "per_class": dict(zip(paper["classes"], ref["per_class"]))},
    "readme_ckpt_mIoU": tgt["mIoU"],
    "delta_mIoU_vs_readme": round(miou - tgt["mIoU"], 2),
    "delta_mIoU_vs_paper_table": round(miou - ref["mIoU"], 2),
    "comparable_to_paper": full,
    "pass": (abs(miou - tgt["mIoU"]) <= paper["pass_tolerance_mIoU_abs"]) if full else None,
}
json.dump(res, open(out, "w"), indent=2)
print(json.dumps({k: res[k] for k in ("mode", "comparable_to_paper", "delta_mIoU_vs_readme", "pass")}), "ours mIoU", miou, "IoU", res["ours"]["IoU"], "paper", ref["mIoU"], ref["IoU"])
