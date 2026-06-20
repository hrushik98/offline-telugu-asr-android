#!/usr/bin/env python3
"""
Desktop sanity check: transcribe a 16 kHz mono WAV with the fp32 Telugu pipeline.
Requires `torch` (for the TorchScript preprocessor) in addition to requirements.txt.

Usage: python scripts/infer_te.py path/to/clip.wav
"""
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models" / "indic-conformer-600m"
LANG = "te"


def load_wav(path):
    w = wave.open(path, "rb")
    assert w.getframerate() == 16000, f"expected 16kHz, got {w.getframerate()}"
    raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    if w.getnchannels() > 1:
        raw = raw.reshape(-1, w.getnchannels()).mean(1)
    return torch.from_numpy(raw / 32768.0).unsqueeze(0)


def main(wav_path):
    vocab = json.load(open(SRC / "assets" / "vocab.json"))
    masks = json.load(open(SRC / "assets" / "language_masks.json"))
    mask = masks[LANG]
    blank_id = len([v for v in mask if v]) - 1  # blank is the last masked class

    prep = torch.jit.load(str(SRC / "assets" / "preprocessor.ts"), map_location="cpu")
    enc = ort.InferenceSession(str(ROOT / "models" / "fp32" / "encoder.fp32.onnx"), providers=["CPUExecutionProvider"])
    ctc = ort.InferenceSession(str(ROOT / "models" / "fp32" / "ctc_decoder.fp32.onnx"), providers=["CPUExecutionProvider"])

    wav = load_wav(wav_path)
    t0 = time.time()
    mel, length = prep(input_signal=wav, length=torch.tensor([wav.shape[-1]]))
    outs, _ = enc.run(["outputs", "encoded_lengths"], {"audio_signal": mel.numpy(), "length": length.numpy()})
    logprobs = ctc.run(["logprobs"], {"encoder_output": outs})[0]
    sub = torch.from_numpy(logprobs[:, :, mask]).log_softmax(-1)
    ids = torch.unique_consecutive(sub[0].argmax(-1))
    hyp = "".join(vocab[LANG][i] for i in ids if i != blank_id).replace("▁", " ").strip()
    print("TRANSCRIPT:", hyp)
    print(f"LATENCY: {time.time() - t0:.3f}s for {wav.shape[-1] / 16000:.1f}s audio")


if __name__ == "__main__":
    main(sys.argv[1])
