#!/usr/bin/env python3
"""
Produce the int8 ("Fast") model bundle from the fp32 ONNX export via dynamic quantization.
Run after scripts/prepare_models.py. Output -> models/int8/.
"""
import time
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models" / "indic-conformer-600m" / "assets"
OUT = ROOT / "models" / "int8"
OUT.mkdir(parents=True, exist_ok=True)

for name in ["encoder", "ctc_decoder"]:
    src = SRC / f"{name}.onnx"
    dst = OUT / f"{name}.int8.onnx"
    t0 = time.time()
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
        use_external_data_format=True,
    )
    print(f"{name}: quantized in {time.time() - t0:.1f}s -> {dst}")
