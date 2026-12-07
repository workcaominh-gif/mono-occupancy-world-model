"""Pretty-print obj_measure.json (moving-object diagnostic)."""
import sys, json
from obj_measure import summarize, DYN, NAMES
d = json.load(open(sys.argv[1]))
for mode, md in d.items():
    for reg in ("full", "wedge"):
        print(f"\n=== {mode}-input, {reg} ===")
        for h in ("+1s", "+2s", "+3s"):
            print(f" {h}: moving mIoU / dyn binary IoU / dyn voxels pred:gt")
            for nm, v in md.items():
                s = summarize(v[h][reg]); print(f"   {nm:10s} {s['moving_mIoU']:5.1f} / {s['dyn_binary_IoU']:5.1f} / {s['dyn_pred'] / max(s['dyn_gt'], 1):.2f}   " + " ".join(f"{NAMES[c][:4]} {s[NAMES[c]]['iou']:.0f}" for c in DYN))
        print(" counts at +3s (pred/gt) model:", {NAMES[c][:4]: round(summarize(md['model']['+3s'][reg])[NAMES[c]]['pred'] / max(summarize(md['model']['+3s'][reg])[NAMES[c]]['gt'], 1), 2) for c in DYN})
