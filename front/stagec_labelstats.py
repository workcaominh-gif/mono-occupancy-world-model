"""CPU-only label statistics of the Stage C brake labels (real pedal from the CAN bus expansion) on an infos pkl.
  python stagec_labelstats.py --infos data/front_infos_train.pkl [--can-dir DIR] [--onset-thr 5] [--strong-thr 12] [--json out.json]
No GPU, no GaussianWorld; needs numpy + torch import only because stagec_lib does."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stagec_lib as S
ap = argparse.ArgumentParser(); ap.add_argument("--infos", nargs="+", required=True); ap.add_argument("--can-dir", default=None)
ap.add_argument("--onset-thr", type=float, default=S.ONSET_THR); ap.add_argument("--strong-thr", type=float, default=S.STRONG_THR); ap.add_argument("--json", default=None)
a = ap.parse_args(); res = {}
for f in a.infos:
    st = S.scene_stats(f, a.can_dir, a.onset_thr, a.strong_thr); res[os.path.basename(f)] = st
    print("== %s: %d scenes, %d without CAN data (masked), positions %d (masked no-CAN %d, no CAN sample in window %d, pedal already down at t %d)" % (
        os.path.basename(f), st["n_scenes"], st["n_no_can"], st["positions"], st["no_can_positions"], st["no_window_positions"], st["pre_down_positions"]))
    for k in S.LABEL_KEYS: v = st[k]; print("   %-13s valid %6d  positives %5d  rate %.4f" % (k, v["n_valid"], v["n_pos"], v["rate"]))
    v = st["decel_all_positions"]; print("   brake_decel over ALL positions (incl. no-CAN scenes): %d / %d = %.4f" % (v["n_pos"], v["n_valid"], v["rate"]))
    print("   no-CAN scenes:", st["no_can_scenes"])
if a.json: json.dump(res, open(a.json, "w"), indent=1)
