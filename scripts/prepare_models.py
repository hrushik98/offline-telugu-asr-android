#!/usr/bin/env python3
"""
Prepare all model artifacts for the Telugu on-device ASR app.

This downloads AI4Bharat's *gated* multilingual IndicConformer ONNX export, then:
  1. consolidates the fp32 encoder + CTC head into a clean 2-file bundle  -> models/fp32/
  2. generates the Telugu vocab + language-mask assets                    -> app assets
  3. copies the log-mel preprocessor (TorchScript)                        -> app assets
  4. downloads the CAM++ speaker-embedding model (for diarization)        -> app assets
  5. writes a short silent placeholder test clip                          -> app assets

The int8 bundle is produced separately by scripts/quantize_int8.py.

PREREQUISITE (one-time):
  - Accept the gate at https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual
  - `huggingface-cli login`  (or set HF_TOKEN)  with that account.
"""
import json
import os
import struct
import sys
import urllib.request
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parent.parent
REPO = "ai4bharat/indic-conformer-600m-multilingual"
SRC = ROOT / "models" / "indic-conformer-600m"
FP32 = ROOT / "models" / "fp32"
ASSETS = ROOT / "android-app" / "app" / "src" / "main" / "assets"
LANG = "te"
CAMPPLUS_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
)


def download_source():
    from huggingface_hub import snapshot_download
    print(f"[1/6] Downloading gated ONNX export from {REPO} (~2.5 GB, first run only)…")
    try:
        snapshot_download(
            REPO,
            local_dir=str(SRC),
            allow_patterns=["assets/*", "config.json"],
            ignore_patterns=["assets/joint_*", "assets/rnnt_decoder.onnx"],
        )
    except Exception as e:  # noqa: BLE001
        if "gated" in str(e).lower() or "403" in str(e):
            sys.exit(
                "\nERROR: no access to the gated repo.\n"
                f"  1. Open https://huggingface.co/{REPO} and click 'Agree and access repository'.\n"
                "  2. Run `huggingface-cli login` (or set HF_TOKEN) with that account.\n"
            )
        raise


def consolidate_fp32():
    print("[2/6] Consolidating fp32 encoder + CTC head into models/fp32/ …")
    FP32.mkdir(parents=True, exist_ok=True)
    for name, out in [("encoder", "encoder.fp32.onnx"), ("ctc_decoder", "ctc_decoder.fp32.onnx")]:
        m = onnx.load(str(SRC / "assets" / f"{name}.onnx"), load_external_data=True)
        onnx.save_model(
            m, str(FP32 / out), save_as_external_data=True,
            all_tensors_to_one_file=True, location=out + ".data", size_threshold=1024,
        )
        print(f"      {out}")


def generate_assets():
    print("[3/6] Generating Telugu vocab + mask assets …")
    ASSETS.mkdir(parents=True, exist_ok=True)
    vocab = json.load(open(SRC / "assets" / "vocab.json"))
    masks = json.load(open(SRC / "assets" / "language_masks.json"))
    json.dump(vocab[LANG], open(ASSETS / "te_vocab.json", "w"), ensure_ascii=False)
    te_mask = [i for i, v in enumerate(masks[LANG]) if v]
    json.dump(te_mask, open(ASSETS / "te_mask_indices.json", "w"))
    print(f"      te_vocab.json ({len(vocab[LANG])} tokens), te_mask_indices.json ({len(te_mask)} indices)")

    print("[4/6] Copying preprocessor.ts …")
    (ASSETS / "preprocessor.ts").write_bytes((SRC / "assets" / "preprocessor.ts").read_bytes())


def download_campplus():
    print("[5/6] Downloading CAM++ speaker-embedding model …")
    dst = ASSETS / "campplus.onnx"
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print("      already present")
        return
    urllib.request.urlretrieve(CAMPPLUS_URL, dst)
    print(f"      campplus.onnx ({dst.stat().st_size // 1_000_000} MB)")


def write_silent_clip():
    print("[6/6] Writing silent placeholder test_clip.wav …")
    dst = ASSETS / "test_clip.wav"
    if dst.exists():
        return
    sr, secs = 16000, 1
    n = sr * secs
    data = b"\x00\x00" * n
    with open(dst, "wb") as f:
        f.write(b"RIFF"); f.write(struct.pack("<I", 36 + len(data))); f.write(b"WAVE")
        f.write(b"fmt "); f.write(struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
        f.write(b"data"); f.write(struct.pack("<I", len(data))); f.write(data)


if __name__ == "__main__":
    download_source()
    consolidate_fp32()
    generate_assets()
    download_campplus()
    write_silent_clip()
    print("\nDone. Next: `python scripts/quantize_int8.py`, then `./gradlew assembleDebug`,")
    print("then `scripts/push_to_device.sh`.")
