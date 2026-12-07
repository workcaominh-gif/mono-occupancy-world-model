"""Read the app's console on stdin, save each OCCBENCH-REPORT as <dir>/<prefix>_<units>.json, print a table and exit
when the app says it is done.   usage: collect_reports.py OUT_DIR PREFIX"""
import json
import sys
from pathlib import Path


def summary(r):
    n = max(len(r["frames"]), 1)
    print(f"\n== {r['machine']} | {r['computeUnits']} | {r['encoderIterations']} iterations, splat x{r['splatMultiplier']:g} | {r['totalMedianMs']:.1f} ms median, p90 {r['totalP90Ms']:.1f} "
          f"({r['fps']:.1f} FPS) over {r['iterations']} frames | load {r['loadSeconds']:.1f} s | "
          f"thermal {r['thermalBefore']} -> {r['thermalAfter']}")
    for s in r["stages"]:
        gpu = f"  (GPU busy {s['gpuMedianMs']:.2f})" if s.get("gpuMedianMs") is not None else ""
        print(f"  {s['name']:40s} {s['unit']:8s} {s['medianMs']:7.2f} ms  p90 {s['p90Ms']:7.2f}{gpu}")
    print(f"  voxels equal to fp32 reference {100 * sum(f['vsReference'] for f in r['frames']) / n:.3f} % "
          f"over {n} frames")
    total = {}
    for part, counts in r["placement"].items():
        group = part.rstrip("0123456789")
        for device, c in counts.items():
            total.setdefault(group, {})
            total[group][device] = total[group].get(device, 0) + c
    print("  ops per device:", total)


def main():
    out, prefix = Path(sys.argv[1]), sys.argv[2]
    out.mkdir(parents=True, exist_ok=True)
    saved = 0
    for line in sys.stdin:
        if line.startswith("OCCBENCH-REPORT "):
            _, key, payload = line.split(" ", 2)
            r = json.loads(payload)
            (out / f"{prefix}_{key}.json").write_text(json.dumps(r, indent=1, sort_keys=True))
            summary(r)
            saved += 1
        elif line.startswith("OCCBENCH-DONE"):
            break
        else:
            sys.stdout.write(line)
        sys.stdout.flush()
    print(f"\n{saved} report(s) saved to {out}")
    sys.exit(0 if saved else 1)


if __name__ == "__main__":
    main()
