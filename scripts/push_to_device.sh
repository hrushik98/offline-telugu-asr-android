#!/usr/bin/env bash
# Install the debug APK and load the model bundles into the app's private storage.
#
# Why not `adb push`? The models live in app-private internal storage
# (/data/data/<pkg>/files/models/). ONNX Runtime mmaps the multi-GB external-data file, and
# that mmap fails (EACCES) from the FUSE-backed /sdcard, so we stream the bytes straight into
# internal storage with `run-as ... dd`. `run-as` only works for debuggable builds.
#
# Usage: scripts/push_to_device.sh            # pushes both fp32 + int8
#        scripts/push_to_device.sh int8       # pushes only int8 (skip the 2.4 GB fp32)
set -euo pipefail

PKG="com.teluguasr.app"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APK="$ROOT/android-app/app/build/outputs/apk/debug/app-debug.apk"
BASE="/data/data/$PKG/files/models"
WHICH="${1:-both}"

command -v adb >/dev/null || { echo "adb not found (install android platform-tools)"; exit 1; }
[ -f "$APK" ] || { echo "APK not found — run: cd android-app && ./gradlew assembleDebug"; exit 1; }
adb get-state >/dev/null 2>&1 || { echo "no authorized device (enable USB debugging + tap Allow)"; exit 1; }

echo "==> Installing APK"
adb install -r -d "$APK"
adb shell pm grant "$PKG" android.permission.RECORD_AUDIO || true

push_bundle() {  # <local_dir> <device_subdir> <files...>
  local dir="$1" sub="$2"; shift 2
  adb shell run-as "$PKG" mkdir -p "$BASE/$sub"
  for f in "$@"; do
    echo "    $sub/$f"
    cat "$ROOT/models/$dir/$f" | adb shell run-as "$PKG" dd of="$BASE/$sub/$f" 2>/dev/null
  done
}

if [ "$WHICH" = "both" ] || [ "$WHICH" = "int8" ]; then
  echo "==> Pushing int8 bundle (~658 MB)"
  push_bundle int8 int8 encoder.int8.onnx encoder.int8.onnx.data ctc_decoder.int8.onnx ctc_decoder.int8.onnx.data
fi
if [ "$WHICH" = "both" ] || [ "$WHICH" = "fp32" ]; then
  echo "==> Pushing fp32 bundle (~2.4 GB, ~70s)"
  push_bundle fp32 fp32 encoder.fp32.onnx encoder.fp32.onnx.data ctc_decoder.fp32.onnx ctc_decoder.fp32.onnx.data
fi

echo "==> Done. Launching app."
adb shell am start -n "$PKG/.MainActivity" >/dev/null
