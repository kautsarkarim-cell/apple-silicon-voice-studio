# Apple Silicon Voice Studio

**Zero-Token Offline AI Voiceover & Broadcast FFmpeg Mastering Engine for Apple Silicon (MLX).**

Eliminate recurring cloud TTS bills, `429` rate-limit failures, and third-party script data egress by running multi-voice local synthesis (`mlx-community/OmniVoice-bf16`) and broadcast-grade sidechain audio mastering directly on Apple Silicon—at **$0 marginal API cost**.

![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3B82F6?style=flat-square)
![Apple Silicon MLX](https://img.shields.io/badge/Apple%20Silicon-MLX%20Metal-111827?style=flat-square)
![API Cost: $0](https://img.shields.io/badge/API%20Cost-%240%20Offline-059669?style=flat-square)
![FFmpeg Sidechain](https://img.shields.io/badge/Mastering-FFmpeg%20Sidechain-F59E0B?style=flat-square)

![Apple Silicon Voice Studio Overview](docs/assets/og-preview.png)

---

## Why This Exists (Executive ROI Benchmark)

Automated daily video pipelines break in two predictable ways: cloud TTS `429` quota limits during batch renders and inconsistent raw audio levels over background music. **Apple Silicon Voice Studio** solves both locally in a single self-contained Python pipeline.

| Metric | Cloud TTS API (Baseline) | Apple Silicon Voice Studio (MLX) | Impact |
| :--- | :--- | :--- | :--- |
| **Unit Cost / 100 Videos** | ~USD 45–120 / month | **USD 0.00** (100% local) | **-100% OPEX** |
| **Rate Limits / Quotas** | Frequent `429` throttling | **None** (offline batch) | **100% Availability** |
| **Data Privacy** | Third-party cloud egress | **On-device only** | **GDPR-Friendly** |
| **Audio Post-Production** | Manual DAW / external tool | **Automated FFmpeg sidechain** | **Broadcast-Ready** |

---

## System Architecture

```mermaid
flowchart LR
    A["CLI / Batch Spec JSON"] --> B["Voice Bank Manifest<br/>4-Voice Round-Robin"]
    B --> C["Local MLX Inference<br/>OmniVoice-bf16 Metal GPU"]
    C --> D["Raw VO WAV"]
    D --> E["FFmpeg VO Chain<br/>HPF 75Hz + Compressor"]
    F["Local BGM WAV"] --> G["Sidechain Ducking<br/>4.5:1 Auto-Duck"]
    E --> G
    E --> H["Mix + Limiter 0.95"]
    G --> H
    H --> I["44.1kHz Stereo WAV<br/>or AAC 192k MP4 Remux"]
```

### Key Architectural Decisions
- **Offline-First Model Loading (`HF_HUB_OFFLINE=1`):** Attempts instant local cache initialization first (zero network latency), falling back to resilient retries only on first-time model download.
- **Batch-First Execution (1× Model Load):** Renders multiple episodes and scenes in a single Metal GPU session with deterministic 4-voice round-robin rotation (`charon`, `sulafat`, `sadaltager`, `kore`) and automatic skip-on-resume.
- **Broadcast FFmpeg Master Blueprint:** Applies a parameter-validated DSP chain (`highpass=f=75`, vocal compressor, BGM sidechain ducking, brickwall limiter at `0.95`) and supports lossless `-c:v copy` MP4 remuxing (`AAC 192k`, `44.1kHz stereo`, `+faststart`).
- **Privacy & Security by Design:** Zero cloud API keys, zero hardcoded paths, strict numeric bounds on FFmpeg DSP arguments, `shell=False` subprocess execution, and complete separation of private voice recordings via `.gitignore`.

Read the full Architectural Decision Records in [docs/architecture.md](docs/architecture.md) and ROI notes in [docs/benchmarks.md](docs/benchmarks.md).

---

## 1-Command Quickstart

Verify the entire **FFmpeg Master Blueprint** immediately—no MLX model download or API keys required:

```bash
git clone https://github.com/kautsarkarim-cell/apple-silicon-voice-studio.git
cd apple-silicon-voice-studio
bash quickstart.sh --demo
```

For full Apple Silicon MLX voice cloning & synthesis:

```bash
bash quickstart.sh --full
```

---

## Usage

### 1. Prepare Your Voice Bank (Bring Your Own 8–15s WAV)
Initialize a local manifest from the included template:

```bash
python -m src.voice_studio --init-manifest
```

Place clean 8–15 second reference clips under `voice-bank/en/` or `voice-bank/id/` (matching `voice_bank_manifest.json`) and optional background music under `bgm/`. Reference audio files are excluded by `.gitignore` so personal or licensed audio is never committed.

### 2. Single-Shot Local Voiceover (English or Indonesian)

```bash
python -m src.voice_studio \
  --voice charon \
  --lang en \
  --text "Local Apple Silicon inference cuts recurring voice API spend to zero." \
  --out output/clip_01.wav
```

### 3. Multi-Episode Batch Synthesis (1× Model Load + Round-Robin Rotation)

```bash
python -m src.voice_studio \
  --batch examples/batch_spec.example.json \
  --lang en
```

### 4. Standalone FFmpeg Broadcast Mastering (+ Optional MP4 Remux)

```bash
# Master VO + BGM to 44.1kHz stereo WAV
python -m src.voice_studio --master \
  --vo output/clip_01.wav \
  --bgm bgm/bgm_exec_tech.wav \
  --out output/clip_01_mastered.wav

# Or remux directly onto a rendered MP4 with lossless video copy (-c:v copy)
python -m src.voice_studio --master \
  --vo output/clip_01.wav \
  --bgm bgm/bgm_exec_tech.wav \
  --video input_raw.mp4 \
  --out output/final_broadcast.mp4
```

---

## Repository Structure

```text
apple-silicon-voice-studio/
├── README.md
├── LICENSE
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── quickstart.sh
├── src/
│   ├── __init__.py
│   └── voice_studio.py
├── examples/
│   ├── voice_bank_manifest.example.json
│   └── batch_spec.example.json
├── docs/
│   ├── architecture.md
│   ├── benchmarks.md
│   └── assets/
│       └── og-preview.png
├── tests/
│   └── test_voice_studio.py
└── .github/
    └── workflows/
        └── ci.yml
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Author

Architected by **Kautsar** — AI & Automation Systems Architect focusing on local Edge AI (Apple Silicon / MLX), production workflow orchestration, and pragmatic full-stack product engineering.

Licensed under the [MIT License](LICENSE).
