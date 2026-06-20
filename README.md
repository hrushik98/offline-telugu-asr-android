# On-device Telugu Speech-to-Text (Android)

Fully **offline** Telugu speech recognition that runs **entirely on a phone** — no cloud, no API
calls — with **live streaming** transcription and **per-speaker color diarization**. Tested on a
Samsung S24 Ultra and a budget Moto G34 5G.

> **What this is (and isn't).** The models are *off-the-shelf*: the acoustic model is
> [AI4Bharat IndicConformer](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual)
> and the speaker model is [3D-Speaker CAM++](https://github.com/k2-fsa/sherpa-onnx). **No model was
> trained here.** This repo is the *engineering* to make them run well on a phone: ONNX Runtime +
> PyTorch Mobile inference, a hand-written Kaldi-compatible fbank in Kotlin (matches the reference
> to 4 decimals), ~3× latency tuning, chunked streaming with VAD, and utterance-level speaker
> clustering rendered as colors.

## Why

Built so people like a Deaf grandparent who reads Telugu can follow a live conversation as
on-screen text — captured and transcribed on the device itself, with no internet required.

## How it works

```
mic → VAD-segmented utterance ─┬─► preprocessor.ts (log-mel)  ─► encoder.onnx ─► ctc_decoder.onnx ─► greedy CTC decode → text
                               └─► Kaldi fbank (Kotlin)        ─► campplus.onnx ─► cosine clustering → speaker id → color
```

- **ASR:** `preprocessor.ts` (TorchScript log-mel) → FastConformer `encoder.onnx` → `ctc_decoder.onnx`,
  greedy CTC decode over the Telugu language-mask, in Kotlin.
- **Streaming:** continuous capture, energy VAD endpointing, re-decode of the growing utterance for
  live partials, finalize on a pause.
- **Diarization:** each finalized utterance → CAM++ speaker embedding → online cosine clustering →
  the segment is colored by speaker.
- **Two model bundles, switchable in-app:** `Accurate (fp32)` and `Fast (int8)`.

## Requirements

- Python 3.10+ and ~6 GB free disk for model prep
- Android SDK + `adb` (platform-tools); JDK 17 (the one bundled with Android Studio works)
- An arm64 Android phone, Android 8.0+, ~3–4 GB free storage, USB debugging enabled
- A **Hugging Face account** that has accepted the gated model's terms (see below)

## Setup

### 1. Accept the gated model & log in
The acoustic model is gated. Open
**https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual** and click
**“Agree and access repository”**, then:
```bash
pip install -r scripts/requirements.txt
huggingface-cli login          # paste a token from huggingface.co/settings/tokens
```

### 2. Prepare the models (downloads ~2.5 GB, first run only)
```bash
python scripts/prepare_models.py     # downloads export, builds models/fp32/, generates app assets
python scripts/quantize_int8.py      # builds models/int8/  (the "Fast" bundle)
```

### 3. Build the APK
```bash
cd android-app
echo "sdk.dir=$ANDROID_HOME" > local.properties   # or point at your Android SDK
./gradlew assembleDebug
cd ..
```

### 4. Install + load models onto the phone
```bash
scripts/push_to_device.sh            # both bundles  (use `int8` to skip the 2.4 GB fp32)
```
This installs the APK, grants the mic permission, and streams the model files into the app's
private storage. (Reinstalling the app wipes that storage — re-run this script if so.)

## Using the app

- Tap the **mic** to start/stop live transcription. Speak Telugu; words appear as you talk and
  finalize on a pause.
- Tap the **title** to switch **Accurate (fp32)** ↔ **Fast (int8)**.
- With multiple speakers, each person's text shows in a distinct color.

## Performance (≈10 s utterance, warm)

| Phone | Fast (int8) | Accurate (fp32) |
| ----- | ----------- | --------------- |
| Galaxy S24 Ultra (SD 8 Gen 3) | ~0.7 s | ~1.3 s |
| Moto G34 5G (SD 695) | ~1.3 s | ~3.0 s |

## Credits

- Acoustic model — [AI4Bharat IndicConformer](https://github.com/AI4Bharat/IndicConformerASR) (multilingual, 22 Indian languages)
- Speaker model — [3D-Speaker CAM++](https://www.modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common) via [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
- Runtimes — [ONNX Runtime](https://onnxruntime.ai/), [PyTorch Mobile](https://pytorch.org/mobile/)

## Notes & license

- Model weights are **not** included here and are governed by their own licenses — the scripts fetch
  them with your own Hugging Face access.
- This is a **debug** build (debuggable, ad-hoc signed) intended for sideloading/testing, not the
  Play Store.
- App/build code in this repo: MIT (see `LICENSE`).
