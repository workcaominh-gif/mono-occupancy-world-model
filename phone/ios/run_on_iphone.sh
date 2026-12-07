#!/usr/bin/env bash
# Build OccBench, install it on the iPhone and run the benchmark on all four Core ML compute-unit settings.
#   ./run_on_iphone.sh [device-udid] [timed frames]       (phone connected, unlocked, Developer Mode on)
# Reports land in ../results/iphone_<units>.json; a summary table is printed at the end.
# Env: UNITS=ane|all|gpu|cpu|sweep (default sweep), BUILD_ONLY=1 (stop after the signed build).
set -euo pipefail
cd "$(dirname "$0")"
DEVICE=${1:?usage: run_on_iphone.sh DEVICE_UDID [frames]}   # `xcrun devicectl list devices`
FRAMES=${2:-100}
BUNDLE=dev.example.OccBench
if [ ! -f Resources/Metal/weights.bin ] || [ ! -f Resources/Frames/frames.json ]; then
  echo "assets missing: run  ../.venv/bin/python ../coreml/convert.py && ../.venv/bin/python ../coreml/make_app_assets.py"; exit 1
fi
command -v xcodegen >/dev/null || { echo "install xcodegen (brew install xcodegen)"; exit 1; }
xcodegen generate --quiet
LOG=../build/xcodebuild.log; mkdir -p ../build ../results
echo "building (log: $LOG)"
xcodebuild -project OccBench.xcodeproj -scheme OccBench -configuration Release -destination 'generic/platform=iOS' \
  -derivedDataPath ../build/DerivedData build > "$LOG" 2>&1 || { grep -E "error:" "$LOG" | head -20; exit 1; }
APP=../build/DerivedData/Build/Products/Release-iphoneos/OccBench.app
echo "built $APP"
[ "${BUILD_ONLY:-0}" = 1 ] && exit 0
xcrun devicectl device install app --device "$DEVICE" "$APP"
echo "running; the first launch compiles the models for the Neural Engine. Keep the phone unlocked."
xcrun devicectl device process launch --console --terminate-existing --device "$DEVICE" "$BUNDLE" -- \
  --autorun --units "${UNITS:-sweep}" --iterations "$FRAMES" 2>&1 | python3 collect_reports.py ../results iphone
