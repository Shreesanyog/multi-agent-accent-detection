"""Tests for SSRF URL guard, RBAC, English+Hindi language/lexical/rubric, CPU DSP, budget & Critic audits."""

from __future__ import annotations

import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from accent_platform.mcp.server import ToolContext, ToolServer
from accent_platform.memory.store import Store
from accent_platform.security.auth import AuthService, require_permission
from accent_platform.security.url_guard import extract_youtube_video_id, validate_media_source
from accent_platform.services.budget import RunBudget
from accent_platform.tools.runtime import MediaRuntime


def _write_test_wav(path: Path, duration_sec: float = 3.0, sr: int = 16000) -> None:
    n_frames = int(duration_sec * sr)
    buf = bytearray()
    for i in range(n_frames):
        t = i / float(sr)
        env = 0.5 * (1.0 + math.sin(2.0 * math.pi * 4.0 * t))
        val = env * 0.6 * math.sin(2.0 * math.pi * 160.0 * t)
        buf.extend(struct.pack("<h", int(val * 20000)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))


class TestToolsAndSecurity(unittest.TestCase):
    def test_ssrf_url_guard_blocks_internal_targets_and_allows_public(self):
        for bad in (
            "http://127.0.0.1:8000/secret.mp4",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/internal.wav",
            "http://localhost/video.mp4",
            "file:///etc/passwd",
        ):
            with self.assertRaises(PermissionError):
                validate_media_source(bad, resolve_dns=False)

        yt = validate_media_source("https://www.youtube.com/watch?v=dQw4w9WgXcQ", resolve_dns=False)
        self.assertEqual(yt["source_type"], "youtube")
        self.assertEqual(extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ"), "dQw4w9WgXcQ")

        loom = validate_media_source("https://www.loom.com/share/1234567890abcdef", resolve_dns=False)
        self.assertEqual(loom["source_type"], "loom")

    def test_rbac_auth_and_memory_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "control.db")
            auth = AuthService(store)
            admin = auth.register("admin_one", "Secret#123", role="admin")
            regular = auth.register("user_one", "Secret#456", role="user")

            self.assertIsNotNone(auth.authenticate("admin_one", "Secret#123"))
            self.assertIsNone(auth.authenticate("admin_one", "wrongpass"))

            require_permission(admin, "manage_users")
            with self.assertRaises(PermissionError):
                require_permission(regular, "manage_users")

            store.write_memory(admin.id, "accent_preferences", "k1", "admin_only")
            self.assertEqual(len(store.search_memory(admin.id, "accent_preferences")), 1)
            self.assertEqual(len(store.search_memory(regular.id, "accent_preferences")), 0)

    def test_language_detection_english_hindi_and_spanish(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "c.db")
            rt_both = MediaRuntime("r1", Path(tmp) / "c1", Path(tmp) / "s1", "", analysis_mode="english_and_hindi")
            srv_both = ToolServer(ToolContext(runtime=rt_both, store=store, user_id=1))

            en = srv_both.call("detect_text_language", {"transcript": "Hello everyone, welcome back to the channel. Today we will discuss engineering."})
            self.assertTrue(en["is_english"])
            self.assertTrue(en["is_supported_language"])
            self.assertEqual(en["language_family"], "english")

            hi = srv_both.call("detect_text_language", {"transcript": "नमस्ते दोस्तों आज हम इस वीडियो में बात करेंगे"})
            self.assertTrue(hi["is_hindi"])
            self.assertTrue(hi["is_supported_language"])
            self.assertEqual(hi["language_family"], "hindi")

            es = srv_both.call("detect_text_language", {"transcript": "Hola amigos, muchas gracias por venir con una pregunta muy buena para nosotros."})
            self.assertFalse(es["is_supported_language"])
            self.assertEqual(es["language_family"], "other")

            # Strict English-Only mode gates Hindi cleanly
            rt_en = MediaRuntime("r2", Path(tmp) / "c2", Path(tmp) / "s2", "", analysis_mode="english_only")
            srv_en = ToolServer(ToolContext(runtime=rt_en, store=store, user_id=1))
            hi_strict = srv_en.call("detect_text_language", {"transcript": "नमस्ते दोस्तों आज हम इस वीडियो में बात करेंगे"})
            self.assertFalse(hi_strict["is_supported_language"])
            rt_both.cleanup()
            rt_en.cleanup()

    def test_hindi_and_english_rubric_and_lexical_scanners(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "c.db")
            server = ToolServer(ToolContext(runtime=None, store=store, user_id=1))

            en_rubric = server.call("search_accent_lexicon", {"language_family": "english"})
            hi_rubric = server.call("search_accent_lexicon", {"language_family": "hindi"})
            self.assertGreaterEqual(en_rubric["count"], 7)
            self.assertGreaterEqual(hi_rubric["count"], 7)

            bambaiya = server.call(
                "analyze_lexical_markers",
                {"transcript": "Bole to apun ekdum bindass aur jhakaas kaam karta hai fatak se.", "language_family": "hindi"},
            )
            self.assertEqual(bambaiya["ranked_lexical_signals"][0]["accent"], "Mumbai / Marathi-Influenced Hindi (Bambaiya)")

            punjabi = server.call(
                "analyze_lexical_markers",
                {"transcript": "ओए पाजी की हाल है, सब कुछ एकदम वधिया और चंगा है सच्ची!", "language_family": "hindi"},
            )
            self.assertEqual(punjabi["ranked_lexical_signals"][0]["accent"], "Punjabi-Influenced Hindi")

    def test_local_wav_extraction_and_cpu_acoustic_dsp_without_ffmpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples_dir = Path(tmp) / "samples"
            samples_dir.mkdir()
            _write_test_wav(samples_dir / "voice_demo.wav", duration_sec=3.0)

            budget = RunBudget(max_audio_calls=2, max_estimated_cost_usd=0.05)
            runtime = MediaRuntime(
                run_id="dsp_test",
                cache_dir=Path(tmp) / "cache",
                samples_dir=samples_dir,
                gemini_api_key="",
                budget=budget,
            )
            server = ToolServer(ToolContext(runtime=runtime, store=Store(Path(tmp) / "c.db"), user_id=1))

            clip = server.call("extract_audio_clip", {"url": "sample://voice_demo.wav", "duration_seconds": 30.0})
            self.assertTrue(clip["clip_id"].startswith("clip_"))
            self.assertEqual(clip["sample_rate_hz"], 16000)

            dsp = server.call("extract_acoustic_features", {"clip_id": clip["clip_id"]})
            self.assertGreater(dsp["duration_seconds"], 1.5)
            self.assertIsNotNone(dsp["pitch_f0_hz"]["mean"])
            self.assertAlmostEqual(dsp["pitch_f0_hz"]["mean"], 160.0, delta=15.0)
            runtime.cleanup()

    def test_evidence_audit_english_hindi_cross_language_and_strict_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "c.db")
            budget = RunBudget(max_audio_calls=1, max_estimated_cost_usd=0.05)
            rt_both = MediaRuntime("a1", Path(tmp) / "c1", Path(tmp) / "s1", "", analysis_mode="english_and_hindi", budget=budget)
            srv_both = ToolServer(ToolContext(runtime=rt_both, store=store, user_id=1))

            # 1. Valid Hindi regional accent passes under english_and_hindi
            good_hi = srv_both.call(
                "audit_accent_evidence",
                {
                    "detected_language": "Hindi",
                    "language_family": "hindi",
                    "is_english": False,
                    "is_hindi": True,
                    "predicted_accent": "Bihari / Eastern UP Hindi (Bhojpuri-Awadhi Influenced)",
                    "raw_confidence": 0.84,
                    "acoustic_accent": "Bihari / Eastern UP Hindi",
                    "linguistic_accent": "Bihari / Eastern UP Hindi",
                    "audio_duration_seconds": 30.0,
                },
            )
            self.assertTrue(good_hi["approved"])
            self.assertEqual(good_hi["recommended_calibrated_confidence"], 0.84)

            # 2. Cross-language hallucination (British English on Hindi speech) is BLOCKED
            bad_cross = srv_both.call(
                "audit_accent_evidence",
                {
                    "detected_language": "Hindi",
                    "language_family": "hindi",
                    "is_english": False,
                    "is_hindi": True,
                    "predicted_accent": "British English (RP / Southern England)",
                    "raw_confidence": 0.88,
                    "audio_duration_seconds": 30.0,
                },
            )
            self.assertFalse(bad_cross["approved"])
            self.assertLessEqual(bad_cross["recommended_calibrated_confidence"], 0.30)

            # 3. Strict English-Only mode blocks Hindi accent prediction
            rt_en = MediaRuntime("a2", Path(tmp) / "c2", Path(tmp) / "s2", "", analysis_mode="english_only", budget=RunBudget())
            srv_en = ToolServer(ToolContext(runtime=rt_en, store=store, user_id=1))
            blocked_hi = srv_en.call(
                "audit_accent_evidence",
                {
                    "detected_language": "Hindi",
                    "language_family": "hindi",
                    "is_english": False,
                    "is_hindi": True,
                    "predicted_accent": "Standard / Delhi Hindi (Khari Boli)",
                    "raw_confidence": 0.85,
                    "audio_duration_seconds": 30.0,
                },
            )
            self.assertFalse(blocked_hi["approved"])

            # 4. Budget guard blocks exceeding max_audio_calls
            budget.record_audio_call("test", 30.0)
            with self.assertRaises(PermissionError):
                budget.check_audio_call_allowed(30.0)

            rt_both.cleanup()
            rt_en.cleanup()


if __name__ == "__main__":
    unittest.main()
