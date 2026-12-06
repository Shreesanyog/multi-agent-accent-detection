"""Per-run MediaRuntime managing bounded audio clips, caching, analysis_mode, and Gemini access."""

from __future__ import annotations

import hashlib
import shutil
import threading
from pathlib import Path
from typing import Any


class MediaRuntime:
    """Isolated per-run media workspace and clip registry."""

    def __init__(
        self,
        run_id: str,
        cache_dir: Path,
        samples_dir: Path,
        gemini_api_key: str,
        primary_model: str = "gemini-2.5-flash",
        analysis_mode: str = "english_and_hindi",
        phonetics_thinking_budget: int = 512,
        max_audio_sample_seconds: int = 45,
        fast_language_probe_seconds: int = 15,
        max_download_mb: int = 50,
        media_timeout_seconds: int = 25,
        budget: Any = None,
    ) -> None:
        self.run_id = run_id
        self.work_dir = Path(cache_dir).resolve() / run_id
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir = Path(samples_dir).resolve()
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.gemini_api_key = gemini_api_key
        self.primary_model = primary_model
        self.analysis_mode = analysis_mode
        self.phonetics_thinking_budget = phonetics_thinking_budget
        self.max_audio_sample_seconds = max_audio_sample_seconds
        self.fast_language_probe_seconds = fast_language_probe_seconds
        self.max_download_mb = max_download_mb
        self.media_timeout_seconds = media_timeout_seconds
        self.budget = budget
        self._lock = threading.Lock()
        self._clips: dict[str, dict[str, Any]] = {}
        self._phonetics_cache: dict[str, dict[str, Any]] = {}
        self._stt_cache: dict[str, dict[str, Any]] = {}

    def register_clip(self, wav_path: Path, metadata: dict[str, Any]) -> str:
        raw_key = f"{wav_path.resolve()}:{metadata.get('start_seconds', 0)}:{metadata.get('duration_seconds', 0)}"
        clip_id = "clip_" + hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:10]
        with self._lock:
            self._clips[clip_id] = {
                "clip_id": clip_id,
                "wav_path": str(wav_path.resolve()),
                **metadata,
            }
        return clip_id

    def get_clip(self, clip_id: str) -> dict[str, Any]:
        with self._lock:
            if clip_id not in self._clips:
                available = sorted(self._clips.keys())
                raise KeyError(f"Unknown clip_id '{clip_id}'. Available clips: {available}")
            return dict(self._clips[clip_id])

    def list_clips(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._clips.values()]

    def get_cached_stt(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            val = self._stt_cache.get(key)
            return dict(val) if val is not None else None

    def set_cached_stt(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._stt_cache[key] = dict(value)

    def get_cached_phonetics(self, clip_id: str) -> dict[str, Any] | None:
        with self._lock:
            val = self._phonetics_cache.get(clip_id)
            return dict(val) if val is not None else None

    def set_cached_phonetics(self, clip_id: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._phonetics_cache[clip_id] = dict(value)

    def cleanup(self) -> None:
        try:
            if self.work_dir.exists():
                shutil.rmtree(self.work_dir, ignore_errors=True)
        except OSError:
            pass
