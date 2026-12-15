"""Unit, security regression, and end-to-end smoke tests for Apple Silicon Voice Studio."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path

from src import voice_studio as vs


class TestVoiceStudioCore(unittest.TestCase):
    def test_round_robin_voice_rotation(self) -> None:
        self.assertEqual(vs.select_round_robin_voice(1), "charon")
        self.assertEqual(vs.select_round_robin_voice(2), "sulafat")
        self.assertEqual(vs.select_round_robin_voice(3), "sadaltager")
        self.assertEqual(vs.select_round_robin_voice(4), "kore")
        self.assertEqual(vs.select_round_robin_voice(5), "charon")
        self.assertEqual(vs.select_round_robin_voice(1, override="KORE"), "kore")

    def test_invalid_voice_or_episode_raises(self) -> None:
        with self.assertRaises(ValueError):
            vs.select_round_robin_voice(0)
        with self.assertRaises(ValueError):
            vs.select_round_robin_voice(1, override="unknown_voice")

    def test_scene_id_sanitization_blocks_path_traversal(self) -> None:
        self.assertEqual(vs.sanitize_scene_id("s1_hook"), "s1_hook")
        self.assertEqual(vs.sanitize_scene_id("ep01-scene.2"), "ep01-scene.2")
        for bad_id in ("../escape", "../../etc/passwd", "/tmp/overwrite", ".hidden", "sub/dir", "a..b", ""):
            with self.assertRaises(ValueError, msg=f"Should reject unsafe scene id: {bad_id!r}"):
                vs.sanitize_scene_id(bad_id)

    def test_audio_param_validation_blocks_unsafe_and_non_finite_values(self) -> None:
        for kwargs in (
            {"speed": 0.1},
            {"speed": float("nan")},
            {"speed": float("inf")},
            {"vo_gain": 5.0},
            {"vo_gain": float("nan")},
            {"bgm_volume": -0.2},
            {"bgm_volume": float("inf")},
            {"vo_delay_ms": 99999},
            {"tail_pad_s": -1.0},
        ):
            with self.assertRaises(ValueError):
                vs.validate_audio_params(**kwargs)
        with self.assertRaises(ValueError):
            vs.build_master_filtergraph(total_dur=float("nan"))
        with self.assertRaises(ValueError):
            vs.build_master_filtergraph(total_dur=float("inf"))

    def test_filtergraph_contains_master_blueprint_stages(self) -> None:
        flt = vs.build_master_filtergraph(total_dur=12.5)
        self.assertIn("highpass=f=75", flt)
        self.assertIn("acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120", flt)
        self.assertIn("sidechaincompress=threshold=0.025:ratio=4.5:attack=35:release=380:makeup=1.0", flt)
        self.assertIn("alimiter=limit=0.95:attack=5:release=50", flt)

    def test_example_manifest_and_batch_spec_are_valid_relative_json(self) -> None:
        manifest, manifest_dir = vs.load_manifest(vs.EXAMPLE_MANIFEST_PATH)
        self.assertIn("en", manifest)
        self.assertIn("id", manifest)
        for lang in ("en", "id"):
            for voice in vs.VOICE_ROTATION:
                entry = manifest[lang][voice]
                self.assertFalse(Path(entry["wav"]).is_absolute(), "Example manifest must use relative paths")
                self.assertTrue(entry["refText"].strip())
        self.assertEqual(manifest_dir, vs.EXAMPLE_MANIFEST_PATH.parent)

        batch_path = vs.PROJECT_ROOT / "examples" / "batch_spec.example.json"
        batch_data = json.loads(batch_path.read_text(encoding="utf-8"))
        self.assertIsInstance(batch_data, list)
        self.assertGreaterEqual(len(batch_data), 2)

    def test_dotenv_parsing_does_not_mutate_os_environ(self) -> None:
        key = "VOICE_STUDIO_TEST_ONLY_VAR"
        prev = os.environ.pop(key, None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                env_file = Path(tmp) / ".env"
                env_file.write_text(
                    f"# comment\nexport {key}=id\nVOICE_STUDIO_MODEL='custom/model'\n",
                    encoding="utf-8",
                )
                parsed = vs.load_dotenv_defaults(env_file)
                self.assertEqual(parsed[key], "id")
                self.assertEqual(parsed["VOICE_STUDIO_MODEL"], "custom/model")
                self.assertNotIn(key, os.environ)
        finally:
            if prev is not None:
                os.environ[key] = prev

    def test_load_model_resilient_restores_hf_hub_offline_on_success(self) -> None:
        prev = os.environ.pop("HF_HUB_OFFLINE", None)
        fake_pkg = types.ModuleType("mlx_audio")
        fake_tts = types.ModuleType("mlx_audio.tts")
        fake_utils = types.ModuleType("mlx_audio.tts.utils")
        observed_flags: list[str | None] = []

        def fake_load_model(model_id: str) -> str:
            observed_flags.append(os.environ.get("HF_HUB_OFFLINE"))
            return f"loaded:{model_id}"

        fake_utils.load_model = fake_load_model  # type: ignore[attr-defined]
        saved_modules = {k: sys.modules.get(k) for k in ("mlx_audio", "mlx_audio.tts", "mlx_audio.tts.utils")}
        sys.modules["mlx_audio"] = fake_pkg
        sys.modules["mlx_audio.tts"] = fake_tts
        sys.modules["mlx_audio.tts.utils"] = fake_utils
        try:
            result = vs.load_model_resilient("demo/model", offline_first=True)
            self.assertEqual(result, "loaded:demo/model")
            self.assertEqual(observed_flags, ["1"])
            self.assertNotIn("HF_HUB_OFFLINE", os.environ)
        finally:
            for k, mod in saved_modules.items():
                if mod is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = mod
            if prev is not None:
                os.environ["HF_HUB_OFFLINE"] = prev

    def test_master_rejects_same_file_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vo = tmp_dir / "vo.wav"
            bgm = tmp_dir / "bgm.wav"
            vs._write_synthetic_wav(vo, duration_s=1.0, mode="vo")
            vs._write_synthetic_wav(bgm, duration_s=1.0, mode="bgm")
            with self.assertRaises(ValueError):
                vs.master_audio_with_bgm(vo_wav=vo, bgm_wav=bgm, out_path=vo)

    def test_demo_end_to_end_ffmpeg_mastering(self) -> None:
        try:
            vs.get_ffmpeg_exe()
        except RuntimeError:
            self.skipTest("FFmpeg not installed in this test environment")

        with tempfile.TemporaryDirectory() as tmp:
            out_wav = vs.run_demo(Path(tmp))
            self.assertTrue(out_wav.is_file())
            self.assertGreater(out_wav.stat().st_size, 32_000)
            with wave.open(str(out_wav), "rb") as wf:
                self.assertEqual(wf.getframerate(), 44100)
                self.assertEqual(wf.getnchannels(), 2)
                self.assertGreater(wf.getnframes() / float(wf.getframerate()), 4.5)


if __name__ == "__main__":
    unittest.main()
