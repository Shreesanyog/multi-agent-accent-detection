"""Fast zero-download media metadata inspector using stdlib urllib.request (ZERO httpx)."""

from __future__ import annotations

import urllib.request
import wave
from pathlib import Path
from typing import Any

from pydantic import Field

from accent_platform.contracts import StrictModel
from accent_platform.security.url_guard import validate_media_source

NAME = "probe_media_metadata"
DESCRIPTION = (
    "Inspect media duration, title, available audio streams, and file size WITHOUT downloading "
    "the full video (uses stdlib urllib.request / yt-dlp; no httpx required)."
)

USER_AGENT = "AccentDetectionPlatform/1.1 (Corporate-CPU-Client)"


class Input(StrictModel):
    url: str = Field(
        min_length=3,
        description="Validated public video/audio URL or `sample://<filename>` reference to inspect.",
    )


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    runtime = context.runtime
    validated = validate_media_source(arguments.url, samples_dir=runtime.samples_dir, resolve_dns=True)
    source_type = validated["source_type"]

    if source_type == "local_sample":
        path = Path(validated["local_path"])
        duration = 0.0
        sample_rate = 16000
        if path.suffix.lower() == ".wav":
            with wave.open(str(path), "rb") as wf:
                sample_rate = wf.getframerate()
                duration = round(wf.getnframes() / float(sample_rate or 1), 2)
        return {
            "source_type": source_type,
            "title": path.name,
            "duration_seconds": duration,
            "sample_rate_hz": sample_rate,
            "file_size_mb": round(path.stat().st_size / (1024 * 1024), 3),
            "has_captions_hint": False,
            "recommended_sample_seconds": min(duration or runtime.max_audio_sample_seconds, runtime.max_audio_sample_seconds),
            "security_checks": validated["security_checks"],
        }

    if source_type in ("youtube", "loom"):
        try:
            import yt_dlp  # type: ignore
        except ImportError as exc:
            raise RuntimeError("yt-dlp is required to probe YouTube/Loom metadata.") from exc

        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
            "socket_timeout": runtime.media_timeout_seconds,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(validated["normalized_url"], download=False)
        duration = float(info.get("duration") or 0.0)
        subtitles = list((info.get("subtitles") or {}).keys())
        auto_captions = list((info.get("automatic_captions") or {}).keys())
        return {
            "source_type": source_type,
            "video_id": validated.get("video_id") or info.get("id"),
            "title": str(info.get("title") or "Untitled media"),
            "uploader": str(info.get("uploader") or "Unknown"),
            "duration_seconds": round(duration, 2),
            "detected_metadata_language": info.get("language"),
            "available_subtitles": subtitles[:15],
            "available_auto_captions": auto_captions[:15],
            "has_captions_hint": bool(subtitles or auto_captions),
            "recommended_sample_seconds": min(int(duration) or runtime.max_audio_sample_seconds, runtime.max_audio_sample_seconds),
            "security_checks": validated["security_checks"],
        }

    # Direct MP4/MP3/WAV URL — 100% Python stdlib urllib.request (respects corporate HTTP(S)_PROXY automatically)
    req = urllib.request.Request(
        validated["normalized_url"],
        method="HEAD",
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=runtime.media_timeout_seconds) as resp:
        final_url = resp.geturl()
        if final_url != validated["normalized_url"]:
            validate_media_source(final_url, samples_dir=runtime.samples_dir, resolve_dns=True)
        content_type = resp.headers.get("Content-Type", "unknown")
        content_length = int(resp.headers.get("Content-Length") or 0)

    size_mb = round(content_length / (1024 * 1024), 3) if content_length else None
    checks = list(validated["security_checks"]) + [
        {
            "control": "Stdlib HTTP transport (no httpx)",
            "outcome": "Passed",
            "evidence": "Probed direct media headers via Python stdlib urllib.request with redirect SSRF re-validation.",
        }
    ]
    return {
        "source_type": source_type,
        "title": Path(validated["normalized_url"].split("?")[0]).name or "direct_media",
        "content_type": content_type,
        "file_size_mb": size_mb,
        "exceeds_download_cap": bool(size_mb and size_mb > runtime.max_download_mb),
        "has_captions_hint": False,
        "recommended_sample_seconds": runtime.max_audio_sample_seconds,
        "security_checks": checks,
    }
