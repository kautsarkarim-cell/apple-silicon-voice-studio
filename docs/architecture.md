# Architecture & Design Decisions

This document captures the architectural decisions and DSP design behind **Apple Silicon Voice Studio**.

## System Pipeline

```mermaid
flowchart LR
    A["Batch Spec / CLI Text"] --> B["Voice Bank Manifest<br/>4-Voice Round-Robin"]
    B --> C["Local MLX Engine<br/>OmniVoice-bf16 on Metal GPU"]
    C --> D["Raw PCM WAV<br/>24kHz Mono"]
    D --> E["FFmpeg Master Blueprint<br/>HPF 75Hz + Compressor"]
    F["Local BGM Bed<br/>Stereo WAV"] --> G["Sidechain Ducking<br/>ratio 4.5:1"]
    E --> G
    E --> H["Mix + Brickwall Limiter<br/>0.95 Ceiling"]
    G --> H
    H --> I["44.1kHz Stereo WAV<br/>or AAC 192k MP4 Remux"]
```

## Architectural Decision Records (ADRs)

### ADR-001: Local Apple Silicon MLX Inference over Cloud TTS APIs
- **Context:** Daily automated video pipelines frequently hit cloud TTS `429` quota limits, incur linear per-character OPEX, and send internal scripts to third-party endpoints.
- **Decision:** Run `mlx-community/OmniVoice-bf16` natively via Apple MLX (`mlx-audio`) with `HF_HUB_OFFLINE=1` prioritized on load.
- **Trade-offs:**
  - *Pros:* `$0` marginal cost, zero quota throttling, zero third-party data egress (GDPR-friendly), instant offline startup once cached.
  - *Cons:* Requires Apple Silicon (M1–M4) unified memory for fast Metal GPU inference; initial model download is ~2–3 GB.

### ADR-002: Batch-First Execution (1x Model Load + Resume Skipping)
- **Context:** Reloading a multi-gigabyte neural TTS model per scene adds 5–12 seconds of cold-start latency per clip.
- **Decision:** Support JSON batch specifications (`--batch spec.json`) that initialize the MLX model once across `N` episodes × `M` scenes, with deterministic 4-voice round-robin assignment and automatic skipping of already rendered valid clips (`> 4 KB`).
- **Trade-offs:** Eliminates repeated cold starts and makes interrupted batch jobs safely idempotent.

### ADR-003: Self-Contained FFmpeg Broadcast Mastering via `imageio-ffmpeg`
- **Context:** Raw neural TTS outputs sound thin over background music and vary in dynamic range across takes. Relying on a global `ffmpeg` binary also breaks fresh environments.
- **Decision:** Resolve FFmpeg via `imageio-ffmpeg` (falling back to system `PATH`) and run a fixed, parameter-validated broadcast filtergraph:
  1. **Voiceover Bus:** `aresample=44100`, `aformat=channel_layouts=stereo`, `highpass=f=75` (removes sub-rumble), `acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120`, `volume=1.35`, `adelay=250|250`.
  2. **BGM Bus:** `aresample=44100`, `volume=0.22`, smooth fade-in (`0.8s`) and fade-out (`1.4s`).
  3. **Sidechain Ducking:** `sidechaincompress=threshold=0.025:ratio=4.5:attack=35:release=380:makeup=1.0` driven by a split copy of the processed VO bus.
  4. **Final Limiting & Delivery:** `amix=inputs=2:normalize=0:duration=first`, `alimiter=limit=0.95:attack=5:release=50`, optional lossless video remux (`-c:v copy -c:a aac -b:a 192k -ar 44100 -ac 2 -movflags +faststart`).

### ADR-004: Strict Separation of Engine Code and Voice Assets
- **Context:** Reference voice recordings carry personal/licensing constraints and bloat Git repositories.
- **Decision:** Track only `examples/voice_bank_manifest.example.json` in Git; ignore local `voice-bank/`, `bgm/`, `output/`, and `voice_bank_manifest.json` via `.gitignore`. All DSP parameters are bounds-checked before constructing the FFmpeg filtergraph, and subprocesses never invoke `shell=True`.
