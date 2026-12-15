#!/usr/bin/env python3
"""Apple Silicon Voice Studio — Local Zero-Token AI Voiceover & Broadcast Mastering Engine.

Runs offline voice-cloned synthesis on Apple Silicon via MLX (`mlx-community/OmniVoice-bf16`)
with 4-voice round-robin rotation (`charon`, `sulafat`, `sadaltager`, `kore`), multi-episode
batch execution (1x model load), and an automated FFmpeg Broadcast Mastering pipeline
(75 Hz high-pass, vocal compression, BGM sidechain ducking, brickwall limiter, AAC 192k remux).

Zero cloud TTS API calls. Zero rate limits. Zero data egress.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "mlx-community/OmniVoice-bf16"
DEFAULT_MANIFEST_NAME = "voice_bank_manifest.json"
EXAMPLE_MANIFEST_PATH = PROJECT_ROOT / "examples" / "voice_bank_manifest.example.json"
VOICE_ROTATION: tuple[str, ...] = ("charon", "sulafat", "sadaltager", "kore")
SUPPORTED_LANGS: tuple[str, ...] = ("en", "id")
SAFE_SCENE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
FFMPEG_TIMEOUT_SECONDS = 600


def _strip_matching_quotes(val: str) -> str:
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def load_dotenv_defaults(env_path: Path | None = None) -> dict[str, str]:
    """Read key=value defaults from a local .env file without mutating os.environ."""
    path = env_path or (PROJECT_ROOT / ".env")
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = _strip_matching_quotes(val.strip())
        if key:
            values[key] = val
    return values


def get_setting(key: str, default: str, dotenv: dict[str, str] | None = None) -> str:
    """Resolve a configuration value with priority: process env > .env > default."""
    if key in os.environ and os.environ[key].strip():
        return os.environ[key].strip()
    env_map = dotenv if dotenv is not None else load_dotenv_defaults()
    if key in env_map and env_map[key].strip():
        return env_map[key].strip()
    return default


def resolve_path(raw_path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve relative paths against base_dir (defaults to PROJECT_ROOT)."""
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    root = base_dir if base_dir is not None else PROJECT_ROOT
    return (root / candidate).resolve()


def sanitize_scene_id(raw_id: Any) -> str:
    """Validate scene IDs against strict filename allowlist to prevent path traversal."""
    sid = str(raw_id).strip()
    if not SAFE_SCENE_ID_RE.fullmatch(sid) or ".." in sid:
        raise ValueError(
            f"Invalid scene id '{raw_id}'. Must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$ without '..'."
        )
    return sid


def select_round_robin_voice(episode_number: int, override: str | None = None) -> str:
    """Select one of the 4 reference voices via deterministic 1-indexed round-robin."""
    if override:
        voice = override.strip().lower()
        if voice not in VOICE_ROTATION:
            raise ValueError(f"Unsupported voice '{override}'. Choose from: {', '.join(VOICE_ROTATION)}")
        return voice
    if episode_number < 1:
        raise ValueError("episode_number must be >= 1")
    return VOICE_ROTATION[(episode_number - 1) % len(VOICE_ROTATION)]


def _require_finite(name: str, value: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number (got {value!r})")


def validate_audio_params(
    speed: float = 1.0,
    vo_gain: float = 1.35,
    bgm_volume: float = 0.22,
    vo_delay_ms: int = 250,
    fade_in_s: float = 0.8,
    fade_out_s: float = 1.4,
    tail_pad_s: float = 1.2,
) -> None:
    """Validate numeric DSP parameters to prevent malformed or unsafe FFmpeg filtergraphs."""
    _require_finite("speed", speed)
    _require_finite("vo_gain", vo_gain)
    _require_finite("bgm_volume", bgm_volume)
    _require_finite("fade_in_s", fade_in_s)
    _require_finite("fade_out_s", fade_out_s)
    _require_finite("tail_pad_s", tail_pad_s)

    if not (0.5 <= speed <= 2.0):
        raise ValueError(f"speed must be between 0.5 and 2.0 (got {speed})")
    if not (0.1 <= vo_gain <= 3.0):
        raise ValueError(f"vo_gain must be between 0.1 and 3.0 (got {vo_gain})")
    if not (0.0 <= bgm_volume <= 1.0):
        raise ValueError(f"bgm_volume must be between 0.0 and 1.0 (got {bgm_volume})")
    if isinstance(vo_delay_ms, bool) or not isinstance(vo_delay_ms, int) or not (0 <= vo_delay_ms <= 5000):
        raise ValueError(f"vo_delay_ms must be an integer between 0 and 5000 (got {vo_delay_ms})")
    if not (0.0 <= fade_in_s <= 10.0):
        raise ValueError(f"fade_in_s must be between 0.0 and 10.0 (got {fade_in_s})")
    if not (0.0 <= fade_out_s <= 10.0):
        raise ValueError(f"fade_out_s must be between 0.0 and 10.0 (got {fade_out_s})")
    if not (0.0 <= tail_pad_s <= 30.0):
        raise ValueError(f"tail_pad_s must be between 0.0 and 30.0 (got {tail_pad_s})")


def get_ffmpeg_exe() -> str:
    """Locate FFmpeg binary via imageio-ffmpeg first, falling back to system PATH."""
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except ImportError:
        pass
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    raise RuntimeError(
        "FFmpeg binary not found. Install 'imageio-ffmpeg' (pip install imageio-ffmpeg) "
        "or install ffmpeg on your PATH."
    )


def get_wav_duration(wav_path: Path) -> float:
    """Return WAV duration in seconds using Python's standard library."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        if rate <= 0:
            raise ValueError(f"Invalid sample rate in WAV: {wav_path}")
        return frames / float(rate)


def build_master_filtergraph(
    total_dur: float,
    vo_input_idx: int = 0,
    bgm_input_idx: int = 1,
    vo_gain: float = 1.35,
    bgm_volume: float = 0.22,
    vo_delay_ms: int = 250,
    fade_in_s: float = 0.8,
    fade_out_s: float = 1.4,
) -> str:
    """Construct the broadcast-grade FFmpeg Master Blueprint filtergraph.

    Chain:
    1. VO bus: 44.1kHz stereo -> 75Hz highpass -> vocal compressor -> gain -> slight lead-in delay
    2. BGM bus: 44.1kHz stereo -> trim -> subtle bed volume -> smooth fade-in/out
    3. Sidechain ducking: VO bus ducks BGM automatically (ratio 4.5:1, attack 35ms, release 380ms)
    4. Final mix: amix + brickwall limiter (0.95 ceiling)
    """
    validate_audio_params(
        vo_gain=vo_gain,
        bgm_volume=bgm_volume,
        vo_delay_ms=vo_delay_ms,
        fade_in_s=fade_in_s,
        fade_out_s=fade_out_s,
    )
    _require_finite("total_dur", total_dur)
    if total_dur <= 0.1 or total_dur > 86400.0:
        raise ValueError(f"total_dur must be > 0.1s and <= 86400s (got {total_dur})")

    safe_fade_in = min(fade_in_s, total_dur * 0.25)
    safe_fade_out = min(fade_out_s, total_dur * 0.35)
    fade_out_start = max(0.0, total_dur - safe_fade_out)

    return (
        f"[{vo_input_idx}:a]aresample=44100,aformat=channel_layouts=stereo,"
        f"highpass=f=75,acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120,"
        f"volume={vo_gain:.2f},adelay={vo_delay_ms}|{vo_delay_ms},apad=whole_dur={total_dur:.3f}[vo_bus];"
        f"[{bgm_input_idx}:a]aresample=44100,aformat=channel_layouts=stereo,"
        f"atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,"
        f"volume={bgm_volume:.2f},afade=t=in:st=0:d={safe_fade_in:.2f},"
        f"afade=t=out:st={fade_out_start:.3f}:d={safe_fade_out:.2f}[bgm_bus];"
        "[vo_bus]asplit=2[vo_out][vo_sc];"
        "[bgm_bus][vo_sc]sidechaincompress=threshold=0.025:ratio=4.5:attack=35:release=380:makeup=1.0[bgm_ducked];"
        "[vo_out][bgm_ducked]amix=inputs=2:normalize=0:duration=first,"
        "alimiter=limit=0.95:attack=5:release=50[aout]"
    )


def master_audio_with_bgm(
    vo_wav: Path,
    bgm_wav: Path,
    out_path: Path,
    video_in: Path | None = None,
    vo_gain: float = 1.35,
    bgm_volume: float = 0.22,
    vo_delay_ms: int = 250,
    tail_pad_s: float = 1.2,
    timeout_s: int = FFMPEG_TIMEOUT_SECONDS,
) -> Path:
    """Apply the FFmpeg Master Blueprint to a VO track + BGM bed, optionally remuxing onto a video."""
    validate_audio_params(
        vo_gain=vo_gain,
        bgm_volume=bgm_volume,
        vo_delay_ms=vo_delay_ms,
        tail_pad_s=tail_pad_s,
    )

    vo_resolved = Path(vo_wav).expanduser().resolve()
    bgm_resolved = Path(bgm_wav).expanduser().resolve()
    out_resolved = Path(out_path).expanduser().resolve()
    video_resolved = Path(video_in).expanduser().resolve() if video_in is not None else None

    if not vo_resolved.is_file():
        raise FileNotFoundError(f"VO file not found: {vo_resolved}")
    if not bgm_resolved.is_file():
        raise FileNotFoundError(f"BGM file not found: {bgm_resolved}")
    if video_resolved is not None and not video_resolved.is_file():
        raise FileNotFoundError(f"Input video not found: {video_resolved}")

    input_paths = {vo_resolved, bgm_resolved}
    if video_resolved is not None:
        input_paths.add(video_resolved)
    if out_resolved in input_paths:
        raise ValueError(f"Output path must not overwrite an input file: {out_resolved}")

    ffmpeg = get_ffmpeg_exe()
    vo_dur = get_wav_duration(vo_resolved)
    total_dur = vo_dur + (vo_delay_ms / 1000.0) + tail_pad_s
    out_resolved.parent.mkdir(parents=True, exist_ok=True)

    if video_resolved is not None:
        flt = build_master_filtergraph(
            total_dur=total_dur,
            vo_input_idx=1,
            bgm_input_idx=2,
            vo_gain=vo_gain,
            bgm_volume=bgm_volume,
            vo_delay_ms=vo_delay_ms,
        )
        cmd = [
            ffmpeg, "-y",
            "-i", str(video_resolved),
            "-i", str(vo_resolved),
            "-stream_loop", "-1", "-i", str(bgm_resolved),
            "-filter_complex", flt,
            "-map", "0:v:0",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", "44100",
            "-ac", "2",
            "-movflags", "+faststart",
            "-shortest",
            str(out_resolved),
        ]
    else:
        flt = build_master_filtergraph(
            total_dur=total_dur,
            vo_input_idx=0,
            bgm_input_idx=1,
            vo_gain=vo_gain,
            bgm_volume=bgm_volume,
            vo_delay_ms=vo_delay_ms,
        )
        cmd = [
            ffmpeg, "-y",
            "-i", str(vo_resolved),
            "-stream_loop", "-1", "-i", str(bgm_resolved),
            "-filter_complex", flt,
            "-map", "[aout]",
            "-ar", "44100",
            "-ac", "2",
            str(out_resolved),
        ]

    proc = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg mastering failed (exit {proc.returncode}): {proc.stderr[-600:]}")
    return out_resolved


def load_manifest(manifest_path: Path) -> tuple[dict[str, Any], Path]:
    """Load voice bank manifest JSON and return (data, manifest_dir)."""
    resolved = resolve_path(manifest_path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Voice bank manifest not found: {resolved}\n"
            "Run 'python -m src.voice_studio --init-manifest' to create one from the example template."
        )
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Voice bank manifest root must be a JSON object.")
    return data, resolved.parent


def load_model_resilient(model_id: str, offline_first: bool = True, max_retries: int = 5):
    """Load MLX TTS model from local Hugging Face cache first (zero network latency)."""
    try:
        from mlx_audio.tts.utils import load_model  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "mlx-audio is required for local MLX synthesis. "
            "Install dependencies on Apple Silicon with: pip install -r requirements.txt"
        ) from exc

    if offline_first:
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        try:
            os.environ["HF_HUB_OFFLINE"] = "1"
            return load_model(model_id)
        except Exception:
            pass
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return load_model(model_id)
        except Exception as err:
            last_err = err
            if attempt < max_retries:
                wait_s = min(30, attempt * 6)
                print(
                    f"  [model load retry {attempt}/{max_retries}] {type(err).__name__}: {err} -> wait {wait_s}s",
                    flush=True,
                )
                time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def synth_one(
    model: Any,
    manifest: dict[str, Any],
    manifest_dir: Path,
    voice: str,
    lang: str,
    text: str,
    out_wav: Path,
    speed: float = 1.0,
) -> tuple[float, float]:
    """Synthesize a single WAV clip using local MLX voice cloning."""
    import numpy as np  # type: ignore
    import soundfile as sf  # type: ignore

    validate_audio_params(speed=speed)
    voice_key = select_round_robin_voice(1, override=voice)
    lang_key = "id" if lang.lower().startswith("id") else "en"

    if lang_key not in manifest or voice_key not in manifest[lang_key]:
        raise KeyError(f"Voice '{voice_key}' for language '{lang_key}' missing in manifest.")

    ref = manifest[lang_key][voice_key]
    ref_wav = resolve_path(ref["wav"], base_dir=manifest_dir)
    if not ref_wav.is_file():
        raise FileNotFoundError(
            f"Reference WAV missing for {lang_key}/{voice_key}: {ref_wav}\n"
            "Place a clean 8-15 second reference WAV clip at this path (see README.md)."
        )

    t0 = time.monotonic()
    chunks = []
    sr = 24000
    for res in model.generate(
        text=text,
        lang_code=lang_key,
        ref_audio=str(ref_wav),
        ref_text=ref["refText"],
        speed=speed,
        ref_audio_max_duration_s=15.0,
    ):
        arr = np.asarray(res.audio, dtype=np.float32).reshape(-1)
        chunks.append(arr)
        sr = int(getattr(res, "sample_rate", sr) or sr)

    audio = np.concatenate(chunks) if chunks else np.zeros(sr, dtype=np.float32)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio, sr, subtype="PCM_16")
    gen_s = time.monotonic() - t0
    dur_s = len(audio) / float(sr)
    return dur_s, gen_s


def run_batch(
    model_id: str,
    manifest_path: Path,
    batch_json: Path,
    default_lang: str,
    speed: float = 1.0,
    offline_first: bool = True,
) -> None:
    """Batch synthesize N episodes x M scenes with 1x MLX model load and resume skipping."""
    validate_audio_params(speed=speed)
    manifest, manifest_dir = load_manifest(manifest_path)
    items = json.loads(resolve_path(batch_json).read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError("Batch specification JSON must be a list of episode objects.")

    # Pre-validate all scene IDs before loading the MLX model
    for idx, ep in enumerate(items, start=1):
        for s_idx, sc in enumerate(ep.get("scenes", []), start=1):
            sanitize_scene_id(sc.get("id", f"s{s_idx}"))

    print(f"Loading local MLX model once for {len(items)} episode(s): {model_id}", flush=True)
    t_load = time.monotonic()
    model = load_model_resilient(model_id, offline_first=offline_first)
    print(f"Model ready in {time.monotonic() - t_load:.1f}s (0 API calls).", flush=True)

    for idx, ep in enumerate(items, start=1):
        ep_num = int(ep.get("episode", idx))
        voice = select_round_robin_voice(ep_num, override=ep.get("voice"))
        out_dir = resolve_path(ep["outDir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        tot_dur = 0.0
        for s_idx, sc in enumerate(ep["scenes"], start=1):
            sid = sanitize_scene_id(sc.get("id", f"s{s_idx}"))
            out_wav = (out_dir / f"{sid}.wav").resolve()
            if not out_wav.is_relative_to(out_dir.resolve()):
                raise ValueError(f"Scene output path escapes episode directory: {out_wav}")
            if out_wav.is_file() and out_wav.stat().st_size > 4096:
                try:
                    tot_dur += get_wav_duration(out_wav)
                    print(f"  [skip existing] {ep.get('id', ep_num)}/{sid}", flush=True)
                    continue
                except (wave.Error, ValueError, EOFError):
                    print(f"  [regenerate corrupt] {ep.get('id', ep_num)}/{sid}", flush=True)
            dur, gen = synth_one(
                model=model,
                manifest=manifest,
                manifest_dir=manifest_dir,
                voice=voice,
                lang=ep.get("lang", default_lang),
                text=sc["text"],
                out_wav=out_wav,
                speed=speed,
            )
            tot_dur += dur
            print(
                f"  [{ep.get('id', ep_num)}] {sid} ({voice}): {dur:.2f}s audio in {gen:.2f}s",
                flush=True,
            )
        print(f"OK episode={ep.get('id', ep_num)} voice={voice} total_vo={tot_dur:.2f}s -> {out_dir}", flush=True)


def _write_synthetic_wav(path: Path, duration_s: float, mode: str, sample_rate: int = 24000) -> None:
    """Generate a lightweight synthetic WAV using Python stdlib only (for zero-download --demo)."""
    n_samples = int(duration_s * sample_rate)
    frames = bytearray()
    for i in range(n_samples):
        t = i / float(sample_rate)
        if mode == "vo":
            # Pulsed cadence mimicking speech phrases + silent gaps to exercise sidechain ducking
            phrase_env = 1.0 if (0.3 <= t <= 1.5 or 2.0 <= t <= 3.1) else 0.0
            sample = phrase_env * (
                0.35 * math.sin(2.0 * math.pi * 220.0 * t)
                + 0.18 * math.sin(2.0 * math.pi * 440.0 * t)
            )
        else:
            # Smooth ambient chord bed
            sample = (
                0.20 * math.sin(2.0 * math.pi * 110.0 * t)
                + 0.15 * math.sin(2.0 * math.pi * 164.81 * t)
                + 0.12 * math.sin(2.0 * math.pi * 220.0 * t)
            )
        clamped = max(-0.98, min(0.98, sample))
        frames.extend(struct.pack("<h", int(clamped * 32767)))

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def run_demo(out_dir: Path) -> Path:
    """Run an offline end-to-end smoke test of the FFmpeg Master Blueprint with zero model download."""
    out_dir.mkdir(parents=True, exist_ok=True)
    final_wav = out_dir / "demo_mastered_44k_stereo.wav"
    with tempfile.TemporaryDirectory(prefix="voice_studio_demo_") as tmp:
        tmp_dir = Path(tmp)
        vo_wav = tmp_dir / "synthetic_vo.wav"
        bgm_wav = tmp_dir / "synthetic_bgm.wav"
        _write_synthetic_wav(vo_wav, duration_s=3.6, mode="vo")
        _write_synthetic_wav(bgm_wav, duration_s=6.0, mode="bgm")
        master_audio_with_bgm(vo_wav=vo_wav, bgm_wav=bgm_wav, out_path=final_wav, tail_pad_s=1.0)

    dur = get_wav_duration(final_wav)
    with wave.open(str(final_wav), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
    print(
        f"DEMO OK: {final_wav} | {dur:.2f}s | {sr} Hz | {ch}ch stereo | "
        "FFmpeg Master Blueprint verified ($0 API cost).",
        flush=True,
    )
    return final_wav


def init_manifest(target_path: Path) -> Path:
    """Copy the example manifest to target_path if it does not already exist."""
    if not EXAMPLE_MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Example manifest missing: {EXAMPLE_MANIFEST_PATH}")
    if target_path.exists():
        print(f"Manifest already exists: {target_path}", flush=True)
        return target_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(EXAMPLE_MANIFEST_PATH, target_path)
    print(f"Created manifest template at: {target_path}", flush=True)
    return target_path


def build_arg_parser(dotenv: dict[str, str]) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="voice_studio",
        description="Apple Silicon Voice Studio — Local Zero-Token AI VO & FFmpeg Broadcast Mastering",
    )
    ap.add_argument(
        "--model",
        default=get_setting("VOICE_STUDIO_MODEL", DEFAULT_MODEL, dotenv),
        help="MLX model ID (default: mlx-community/OmniVoice-bf16)",
    )
    ap.add_argument(
        "--manifest",
        default=get_setting("VOICE_BANK_MANIFEST", DEFAULT_MANIFEST_NAME, dotenv),
        help="Path to voice_bank_manifest.json",
    )
    ap.add_argument("--init-manifest", action="store_true", help="Create voice_bank_manifest.json from example")
    ap.add_argument("--demo", action="store_true", help="Run zero-download FFmpeg Master Blueprint smoke test")
    ap.add_argument("--batch", help="Path to JSON batch specification for multi-episode VO generation")
    ap.add_argument("--master", action="store_true", help="Apply FFmpeg Master Blueprint to --vo and --bgm")
    ap.add_argument("--vo", help="Input voiceover WAV path (used with --master)")
    ap.add_argument("--bgm", help="Input BGM WAV path (used with --master)")
    ap.add_argument("--video", help="Optional MP4 video path for lossless -c:v copy remux (used with --master)")
    ap.add_argument("--voice", choices=VOICE_ROTATION, default="charon", help="Reference voice key")
    ap.add_argument(
        "--lang",
        choices=SUPPORTED_LANGS,
        default=get_setting("VOICE_STUDIO_DEFAULT_LANG", "en", dotenv),
        help="Synthesis language (en or id)",
    )
    ap.add_argument("--text", help="Text to synthesize in single-shot mode")
    ap.add_argument("--out", help="Output file path (.wav or .mp4)")
    ap.add_argument("--speed", type=float, default=1.0, help="Speech rate multiplier (0.5 - 2.0)")
    ap.add_argument("--vo-gain", type=float, default=1.35, help="Master Blueprint VO gain (default: 1.35)")
    ap.add_argument("--bgm-volume", type=float, default=0.22, help="Master Blueprint BGM level (default: 0.22)")
    return ap


def main(argv: list[str] | None = None) -> int:
    dotenv = load_dotenv_defaults()
    parser = build_arg_parser(dotenv)
    args = parser.parse_args(argv)
    offline_first = get_setting("VOICE_STUDIO_OFFLINE_FIRST", "1", dotenv) != "0"

    if args.init_manifest:
        init_manifest(resolve_path(args.manifest))
        return 0

    if args.demo:
        out_dir = resolve_path(get_setting("VOICE_STUDIO_OUTPUT_DIR", "output", dotenv))
        run_demo(out_dir)
        return 0

    if args.master:
        if not (args.vo and args.bgm and args.out):
            parser.error("--master requires --vo, --bgm, and --out")
        out_file = master_audio_with_bgm(
            vo_wav=resolve_path(args.vo),
            bgm_wav=resolve_path(args.bgm),
            out_path=resolve_path(args.out),
            video_in=resolve_path(args.video) if args.video else None,
            vo_gain=args.vo_gain,
            bgm_volume=args.bgm_volume,
        )
        print(f"MASTER OK: {out_file}", flush=True)
        return 0

    if args.batch:
        run_batch(
            model_id=args.model,
            manifest_path=Path(args.manifest),
            batch_json=Path(args.batch),
            default_lang=args.lang,
            speed=args.speed,
            offline_first=offline_first,
        )
        return 0

    if not (args.text and args.out):
        parser.error("Provide --demo, --init-manifest, --master, --batch, OR both --text and --out")

    manifest, manifest_dir = load_manifest(Path(args.manifest))
    model = load_model_resilient(args.model, offline_first=offline_first)
    dur, gen = synth_one(
        model=model,
        manifest=manifest,
        manifest_dir=manifest_dir,
        voice=args.voice,
        lang=args.lang,
        text=args.text,
        out_wav=resolve_path(args.out),
        speed=args.speed,
    )
    print(f"OK {args.out} ({dur:.2f}s audio generated in {gen:.2f}s, $0 API cost)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
