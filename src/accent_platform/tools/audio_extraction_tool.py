"""CPU-only, zero-system-FFmpeg, zero-httpx audio extraction & speech-window clipping tool.

Corporate laptop safe:
1. YouTube/Loom: downloads ORIGINAL (non-dubbed) audio-only stream via `yt-dlp` WITHOUT FFmpeg post-processors.
2. Direct MP4/MP3/WAV: streams via Python stdlib `urllib.request` (ZERO `httpx`),
   automatically honoring corporate OS/env proxies and re-validating redirects against SSRF.
3. Decodes and resamples ONLY the requested speech window (`<= max_audio_sample_seconds`)
   to 16 kHz mono 16-bit PCM WAV using PyAV (`av` bundled wheel) or stdlib `wave` fallback.
"""

from __future__ import annotations

import urllib.request
import uuid
import wave
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from accent_platform.contracts import StrictModel
from accent_platform.security.url_guard import validate_media_source

NAME = "extract_audio_clip"
DESCRIPTION = (
    "Download original audio-only media (bounded size, excludes auto-dubbed tracks, no system FFmpeg, no httpx) "
    "and extract a compact 16 kHz mono WAV speech clip (capped to MAX_AUDIO_SAMPLE_SECONDS) using PyAV/wave, "
    "returning an opaque `clip_id` for downstream STT, acoustic DSP, and phonetic tools."
)

TARGET_SAMPLE_RATE = 16000
USER_AGENT = "AccentDetectionPlatform/1.3 (Corporate-CPU-Client)"


class Input(StrictModel):
    url: str = Field(
        min_length=3,
        description="Validated public video/audio URL (YouTube, Loom, direct MP4/MP3/WAV) or `sample://<filename>`.",
    )
    start_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description="Start offset in seconds from which to extract the speech clip.",
    )
    duration_seconds: float = Field(
        default=45.0,
        ge=5.0,
        le=180.0,
        description="Desired speech clip duration in seconds (automatically clamped to config MAX_AUDIO_SAMPLE_SECONDS).",
    )
    skip_leading_silence: bool = Field(
        default=True,
        description="If true, automatically trims quiet intro silence so the speech window maximizes spoken audio.",
    )


def _write_mono_wav(samples_float32: np.ndarray, sample_rate: int, out_path: Path) -> float:
    clipped = np.clip(samples_float32, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return round(len(pcm16) / float(sample_rate), 2)


def _trim_leading_silence(samples: np.ndarray, sample_rate: int, max_trim_sec: float = 12.0) -> tuple[np.ndarray, float]:
    if len(samples) < sample_rate:
        return samples, 0.0
    frame_len = int(sample_rate * 0.1)
    max_frames = min(len(samples) // frame_len, int(max_trim_sec / 0.1))
    peak = float(np.max(np.abs(samples)) or 1e-6)
    threshold = max(0.012, peak * 0.06)
    for idx in range(max_frames):
        chunk = samples[idx * frame_len : (idx + 1) * frame_len]
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        if rms >= threshold:
            trimmed_sec = round(idx * 0.1, 2)
            return samples[idx * frame_len :], trimmed_sec
    return samples, 0.0


def _decode_with_wav_stdlib(in_path: Path, start_sec: float, duration_sec: float, skip_silence: bool) -> tuple[np.ndarray, float, float]:
    with wave.open(str(in_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes.")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    total_duration = round(len(data) / float(sr), 2)
    if sr != TARGET_SAMPLE_RATE and len(data) > 0:
        from scipy.signal import resample_poly

        g = gcd(TARGET_SAMPLE_RATE, sr)
        data = resample_poly(data, TARGET_SAMPLE_RATE // g, sr // g).astype(np.float32)

    start_idx = int(start_sec * TARGET_SAMPLE_RATE)
    end_idx = int((start_sec + duration_sec + (12.0 if skip_silence else 0.0)) * TARGET_SAMPLE_RATE)
    window = data[start_idx:end_idx]
    trimmed = 0.0
    if skip_silence and len(window) > 0:
        window, trimmed = _trim_leading_silence(window, TARGET_SAMPLE_RATE)
    max_samples = int(duration_sec * TARGET_SAMPLE_RATE)
    return window[:max_samples], total_duration, trimmed


def _decode_with_pyav(in_path: Path, start_sec: float, duration_sec: float, skip_silence: bool) -> tuple[np.ndarray, float, float]:
    import av  # type: ignore

    resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=TARGET_SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    target_collect_sec = start_sec + duration_sec + (12.0 if skip_silence else 0.0)
    collected_samples = 0
    total_duration = 0.0

    with av.open(str(in_path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("Media file contains no audio track.")
        stream = audio_streams[0]
        if container.duration:
            total_duration = round(container.duration / 1_000_000.0, 2)

        for frame in container.decode(stream):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames] if resampled_frames is not None else []
            for rf in resampled_frames:
                arr = rf.to_ndarray()
                mono = arr.reshape(-1).astype(np.float32)
                chunks.append(mono)
                collected_samples += len(mono)
            if collected_samples >= int(target_collect_sec * TARGET_SAMPLE_RATE):
                break

    if not chunks:
        raise ValueError("Decoded audio stream was empty.")

    full = np.concatenate(chunks)
    if total_duration <= 0.0:
        total_duration = round(len(full) / float(TARGET_SAMPLE_RATE), 2)

    start_idx = int(start_sec * TARGET_SAMPLE_RATE)
    window = full[start_idx:]
    trimmed = 0.0
    if skip_silence and len(window) > 0:
        window, trimmed = _trim_leading_silence(window, TARGET_SAMPLE_RATE)
    max_samples = int(duration_sec * TARGET_SAMPLE_RATE)
    return window[:max_samples], total_duration, trimmed


def _download_source_media(validated: dict[str, Any], runtime: Any) -> tuple[Path, str, str]:
    source_type = validated["source_type"]
    if source_type == "local_sample":
        return Path(validated["local_path"]), "local_sample_fs", "original_local_file"

    max_bytes = runtime.max_download_mb * 1024 * 1024
    stem = f"raw_{uuid.uuid4().hex[:8]}"

    if source_type in ("youtube", "loom"):
        try:
            import yt_dlp  # type: ignore
        except ImportError as exc:
            raise RuntimeError("yt-dlp is required to download YouTube/Loom audio streams.") from exc

        out_template = str(runtime.work_dir / f"{stem}.%(ext)s")
        # Prefer ORIGINAL speaker audio track and exclude YouTube auto-dubbed tracks!
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "format": (
                "bestaudio[format_note*=original][ext=m4a]/"
                "bestaudio[format_note*=original]/"
                "bestaudio[format_note!*=dubbed][ext=m4a]/"
                "bestaudio[format_note!*=dubbed]/"
                "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio/best[filesize<50M]/best"
            ),
            "outtmpl": out_template,
            "max_filesize": max_bytes,
            "socket_timeout": runtime.media_timeout_seconds,
            "postprocessors": [],
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(validated["normalized_url"], download=True)
            downloaded = ydl.prepare_filename(info)
            audio_track_note = str(info.get("format_note") or info.get("format") or "default_audio")
        path = Path(downloaded)
        if not path.exists():
            matches = list(runtime.work_dir.glob(f"{stem}.*"))
            if not matches:
                raise RuntimeError("yt-dlp finished without producing an audio file.")
            path = matches[0]
        return path, "yt_dlp_audio_only", audio_track_note

    suffix = Path(validated["normalized_url"].split("?")[0]).suffix or ".bin"
    dest = runtime.work_dir / f"{stem}{suffix}"
    req = urllib.request.Request(validated["normalized_url"], headers={"User-Agent": USER_AGENT})
    downloaded_bytes = 0
    with urllib.request.urlopen(req, timeout=runtime.media_timeout_seconds) as resp:
        final_url = resp.geturl()
        if final_url != validated["normalized_url"]:
            validate_media_source(final_url, samples_dir=runtime.samples_dir, resolve_dns=True)
        with dest.open("wb") as fh:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                downloaded_bytes += len(chunk)
                if downloaded_bytes > max_bytes:
                    break
                fh.write(chunk)
    return dest, "stdlib_urllib_streaming", "direct_stream"


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    runtime = context.runtime
    validated = validate_media_source(arguments.url, samples_dir=runtime.samples_dir, resolve_dns=True)
    effective_duration = min(float(arguments.duration_seconds), float(runtime.max_audio_sample_seconds))

    raw_path, transport_used, audio_track_note = _download_source_media(validated, runtime)
    decoder_used = "pyav_bundled_ffmpeg"
    try:
        samples, total_duration, trimmed_silence = _decode_with_pyav(
            raw_path, arguments.start_seconds, effective_duration, arguments.skip_leading_silence
        )
    except ImportError:
        if raw_path.suffix.lower() == ".wav":
            decoder_used = "python_stdlib_wave"
            samples, total_duration, trimmed_silence = _decode_with_wav_stdlib(
                raw_path, arguments.start_seconds, effective_duration, arguments.skip_leading_silence
            )
        else:
            raise RuntimeError(
                "PyAV (`pip install av`) is required to decode compressed audio/video (MP4/M4A/WEBM/MP3) without system FFmpeg."
            )

    out_wav = runtime.work_dir / f"clip_{uuid.uuid4().hex[:8]}.wav"
    actual_duration = _write_mono_wav(samples, TARGET_SAMPLE_RATE, out_wav)
    clip_size_kb = round(out_wav.stat().st_size / 1024.0, 1)

    security_checks = list(validated["security_checks"]) + [
        {
            "control": "No system FFmpeg / No httpx",
            "outcome": "Enforced",
            "evidence": f"Transport={transport_used} ({audio_track_note}); decoded in-process via {decoder_used}.",
        },
        {
            "control": "Bounded download & clip duration",
            "outcome": "Enforced",
            "evidence": f"Max download {runtime.max_download_mb} MB; extracted {actual_duration}s <= {runtime.max_audio_sample_seconds}s cap ({clip_size_kb} KB WAV).",
        },
    ]

    meta = {
        "source_url": validated["normalized_url"],
        "source_type": validated["source_type"],
        "transport_used": transport_used,
        "audio_track_note": audio_track_note,
        "decoder_used": decoder_used,
        "sample_rate_hz": TARGET_SAMPLE_RATE,
        "channels": 1,
        "start_seconds": round(arguments.start_seconds + trimmed_silence, 2),
        "trimmed_leading_silence_seconds": trimmed_silence,
        "duration_seconds": actual_duration,
        "source_total_duration_seconds": total_duration,
        "clip_size_kb": clip_size_kb,
        "estimated_gemini_audio_tokens": int(actual_duration * 32),
        "security_checks": security_checks,
    }
    clip_id = runtime.register_clip(out_wav, meta)
    return {"clip_id": clip_id, **meta}
