# HeartWave

Heart sound analysis in the browser: librosa signal processing, rule-based abnormality flags, interactive visualizations and a clinical-style summary written by Claude Haiku 4.5 on Amazon Bedrock.

## Live demo

https://api.codetrend.com/heartwave/

HeartWave is an educational demo. It is not a medical device, it is not validated for clinical use, and its output is not a diagnosis.

## Overview

Upload a phonocardiogram recording (WAV or MP3), or pick one of two bundled samples, and HeartWave estimates heart rate, checks rhythm regularity and spectral energy for patterns that resemble murmurs or arrhythmia, and renders the recording several ways: a spectrogram, an annotated waveform, a 3D cardiogram and a beating 3D heart driven by the detected BPM.

The extracted metrics are then handed to Claude, which writes a short structured summary (findings, interpretation, recommendations, level of concern). Because that summary is HTML, the server does not trust it: it is reduced to a small tag allowlist with all attributes stripped, and any link the model writes is rebuilt so it can only point to the [DecodeRx](https://api.codetrend.com/decoderx/) medication lookup.

## How it works

```mermaid
flowchart LR
    A[WAV / MP3 upload<br/>or bundled sample] --> L[load + resample 22.05 kHz]
    L --> P[normalize + 20-400 Hz bandpass]
    P --> F["features: envelope, onset,<br/>autocorrelation, spectral HR,<br/>peaks, MFCCs, spectrogram"]
    F --> D[rule-based detector]
    F --> V[matplotlib images + raw arrays]
    D --> S["Claude Haiku 4.5 on Bedrock"]
    F --> S
    S --> Z[tag allowlist + DecodeRx link rebuild]
    V --> UI[Browser: Bootstrap + Three.js]
    D --> UI
    Z --> UI
```

- Heart rate is estimated with four methods (amplitude envelope peaks, onset strength, autocorrelation and spectral analysis) and reconciled into one BPM value: the median when the methods agree, otherwise the most reliable method in a fixed preference order.
- The detector in `analysis/detector.py` applies explicit thresholds: bradycardia under 50 BPM, tachycardia over 100 BPM, peak-interval standard deviation above 0.08 s for possible arrhythmia, sustained mid-frequency energy for a possible murmur, and a signal-quality check.
- `analysis/openai_summary.py` (name kept from an earlier version; it now calls Bedrock) builds the prompt from the metrics, sanitizes the returned HTML, and links known cardiovascular medications and supplements to DecodeRx.

## Features

- WAV and MP3 upload (MP3 decoding needs ffmpeg)
- One-click demo with two bundled recordings, normal and irregular
- Heart rate estimation from four independent methods
- Abnormality flags: murmur-like energy, bradycardia, tachycardia, irregular rhythm, poor signal quality, with confidence scores
- Visualizations: spectrogram, annotated waveform with detected peaks, 3D cardiogram, and a Three.js heart that beats at the detected rate
- Clinical-style summary from Claude Haiku 4.5 on Bedrock, sanitized to an HTML tag allowlist (`b`, `strong`, `p`, `br`, `ul`, `li`, `em`)
- Medications and supplements in the summary link to DecodeRx for a structured medication card
- Graceful fallback text when Bedrock is unavailable

## Tech stack

- Signal processing: librosa, NumPy, SciPy, pydub (ffmpeg for MP3)
- Visualization: matplotlib (server-rendered images), Three.js (3D heart and cardiogram), Bootstrap 5, jQuery
- AI: Claude Haiku 4.5 on Amazon Bedrock (`anthropic[bedrock]` SDK)
- Backend: Python, Flask, Gunicorn
- Hosting: AWS EC2, Bedrock access through the instance role (no stored API keys)

## Project structure

```
HeartWave/
  app.py                       Flask routes: upload, bundled samples, analysis pipeline
  processors/audio.py          Loading, filtering, heart rate, features, visualizations
  analysis/detector.py         Rule-based abnormality detection
  analysis/openai_summary.py   Bedrock summary, HTML allowlist, DecodeRx links
  templates/index.html         Single-page UI (Bootstrap, Three.js)
  samples/                     Demo recordings (CC BY-SA 4.0, see below)
  requirements.txt
  .env.example
```

## Getting started

Prerequisites:

- Python 3.11 (the pinned NumPy 1.24 and SciPy 1.10 builds do not support 3.12)
- ffmpeg on the PATH if you want to analyze MP3 files
- AWS credentials in the default chain (for example `aws configure` or `AWS_PROFILE`) with `bedrock:InvokeModel` permission and access to Claude Haiku 4.5. The default model ID is the US cross-region inference profile `us.anthropic.claude-haiku-4-5-20251001-v1:0`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Optional overrides (see .env.example); the app reads them from the environment
export HEARTWAVE_AWS_REGION=us-east-1

python app.py                    # http://localhost:5000
```

Production runs under Gunicorn: `gunicorn app:app`.

## Sample recordings

The files in `samples/` are derived from "Emily's heartbeat" and "Emma's irregular heartbeat" by EmilyHopeS on Wikimedia Commons, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), trimmed to 15 seconds of mono audio. The same credit is shown in the app next to the sample buttons. The trimmed files are shared under the same license.

- https://commons.wikimedia.org/wiki/File:Emily%27s_heartbeat.wav
- https://commons.wikimedia.org/wiki/File:Emma%27s_irregular_heartbeat.wav

## Known limitations

- Not a medical device. Detection thresholds are hand-tuned heuristics, not a trained or clinically validated model.
- If every heart rate method fails on a recording, the code falls back to a random value between 60 and 100 BPM so the demo can still render, and it synthesizes peak markers when none are detected. Results on poor recordings should be treated as illustrative.
- The summary's recommendations section is prompted to name specific medications and supplements so they can link to DecodeRx; it is generated text, not advice.
- Uploaded files are saved to `uploads/` and not cleaned up, and there is no rate limiting on analysis requests.

> **About this repository.** This is a public snapshot of a project I develop privately. It was published with credentials, account identifiers and private data removed, so its history starts at publication.

## Author

Built by Efraim Hernandez · https://efraprojects.com
