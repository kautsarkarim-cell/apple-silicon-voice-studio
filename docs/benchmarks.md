# Benchmarks & Operational ROI

Measurements collected from daily automated 60-second short-form video production (English & Indonesian narration, 4-voice rotation) running on **Apple M4 (Unified Memory, Metal GPU)**.

## Cloud TTS API vs. Apple Silicon Voice Studio

| Dimension | Cloud TTS API (Baseline) | Apple Silicon Voice Studio (Local MLX) | Delta / Impact |
| :--- | :--- | :--- | :--- |
| **Marginal API Cost (100 videos/month)** | ~USD 45 – 120 / month | **USD 0.00** (on-device) | **-100% recurring OPEX** |
| **Rate Limits & `429` Quota Outages** | Frequent under batch spikes | **None** (100% offline cache) | **Zero quota failures** |
| **Data Privacy / Compliance** | Scripts sent to third-party APIs | **100% on-device execution** | **Zero data egress (GDPR-ready)** |
| **Multi-Episode Cold Start** | Per-request network RTT | **1× model load per batch** | **Predictable throughput** |
| **Audio Post-Processing** | Manual DAW or separate pipeline | **Built-in FFmpeg sidechain ducking** | **Broadcast-ready in 1 command** |
| **Reproducibility** | Dependent on cloud voice deprecation | **Pinned local weights + manifest** | **Deterministic long-term output** |

## Operational Notes

- **Offline Startup:** With `VOICE_STUDIO_OFFLINE_FIRST=1`, `HF_HUB_OFFLINE=1` bypasses Hugging Face network checks entirely when the model is already cached locally.
- **Idempotent Batch Runs:** Existing rendered WAV scenes (`> 4 KB`) are automatically skipped on re-runs, allowing safe retries without regenerating completed scenes.
- **Zero-Download Verification:** Running `python -m src.voice_studio --demo` validates the full FFmpeg Master Blueprint filtergraph (44.1 kHz stereo, sidechain compression, limiting) in under 2 seconds on any macOS or Linux machine with `imageio-ffmpeg`.
