"""Deterministic CPU-only acoustic signal analysis tool (NumPy + SciPy + wave)."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field
from scipy.signal import butter, filtfilt

from accent_platform.contracts import StrictModel

NAME = "extract_acoustic_features"
DESCRIPTION = (
    "Compute objective CPU-only acoustic signal metrics (F0 pitch stats, speech/pause ratio, "
    "syllable-envelope rate, spectral centroid, spectral rolloff, zero-crossing rate) from an "
    "extracted WAV `clip_id` with zero GPU and zero LLM cost."
)


class Input(StrictModel):
    clip_id: str = Field(
        min_length=4,
        description="Opaque `clip_id` returned by `extract_audio_clip`.",
    )


def _estimate_f0_autocorr(frame: np.ndarray, sr: int, fmin: float = 75.0, fmax: float = 350.0) -> float | None:
    frame = frame - np.mean(frame)
    energy = float(np.dot(frame, frame))
    if energy < 1e-6:
        return None
    corr = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
    min_lag = max(1, int(sr / fmax))
    max_lag = min(len(corr) - 1, int(sr / fmin))
    if max_lag <= min_lag:
        return None
    segment = corr[min_lag:max_lag]
    peak_idx = int(np.argmax(segment))
    peak_val = float(segment[peak_idx])
    if peak_val / energy < 0.35:
        return None
    return float(sr / (min_lag + peak_idx))


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    clip = context.runtime.get_clip(arguments.clip_id)
    wav_path = Path(clip["wav_path"])

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if len(samples) < int(sr * 0.5):
        raise ValueError("Audio clip is too short (<0.5s) for acoustic feature extraction.")

    duration = round(len(samples) / float(sr), 2)
    frame_len = int(sr * 0.03)
    hop_len = int(sr * 0.015)
    n_frames = max(1, 1 + (len(samples) - frame_len) // hop_len)

    rms_vals, zcr_vals, centroids, rolloffs, f0_vals = [], [], [], [], []
    window = np.hanning(frame_len)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)

    for idx in range(n_frames):
        start = idx * hop_len
        frame = samples[start : start + frame_len]
        if len(frame) < frame_len:
            break
        rms_vals.append(float(np.sqrt(np.mean(frame * frame))))
        zcr_vals.append(float(np.mean(np.abs(np.diff(np.signbit(frame).astype(np.int8))))))

        spec = np.abs(np.fft.rfft(frame * window)) + 1e-10
        spec_sum = float(np.sum(spec))
        centroids.append(float(np.sum(freqs * spec) / spec_sum))
        cum = np.cumsum(spec) / spec_sum
        roll_idx = int(np.searchsorted(cum, 0.85))
        rolloffs.append(float(freqs[min(roll_idx, len(freqs) - 1)]))

        if idx % 2 == 0:
            f0 = _estimate_f0_autocorr(frame * window, sr)
            if f0 is not None:
                f0_vals.append(f0)

    rms_arr = np.array(rms_vals, dtype=np.float32)
    speech_thresh = max(0.015, float(np.percentile(rms_arr, 30)) * 1.4)
    speech_activity_ratio = round(float(np.mean(rms_arr >= speech_thresh)), 3)
    pause_ratio = round(1.0 - speech_activity_ratio, 3)

    syllable_rate_hz = 0.0
    try:
        env = np.abs(samples)
        b, a = butter(2, 10.0 / (sr / 2.0), btype="low")
        smooth_env = filtfilt(b, a, env)
        ds = smooth_env[::160]
        env_thresh = float(np.mean(ds) + 0.35 * np.std(ds))
        peaks = np.where((ds[1:-1] > ds[:-2]) & (ds[1:-1] > ds[2:]) & (ds[1:-1] > env_thresh))[0]
        active_sec = max(0.5, duration * max(0.15, speech_activity_ratio))
        syllable_rate_hz = round(float(len(peaks) / active_sec), 2)
    except Exception:
        syllable_rate_hz = 0.0

    snr_proxy_db = round(
        float(20.0 * np.log10((float(np.percentile(rms_arr, 90)) + 1e-6) / (float(np.percentile(rms_arr, 10)) + 1e-6))),
        1,
    )

    f0_arr = np.array(f0_vals, dtype=np.float32) if f0_vals else np.array([], dtype=np.float32)
    return {
        "clip_id": arguments.clip_id,
        "duration_seconds": duration,
        "sample_rate_hz": sr,
        "speech_activity_ratio": speech_activity_ratio,
        "pause_ratio": pause_ratio,
        "estimated_syllable_rate_per_sec": syllable_rate_hz,
        "snr_proxy_db": snr_proxy_db,
        "pitch_f0_hz": {
            "voiced_frames": int(len(f0_arr)),
            "mean": round(float(np.mean(f0_arr)), 1) if len(f0_arr) else None,
            "std": round(float(np.std(f0_arr)), 1) if len(f0_arr) else None,
            "p10": round(float(np.percentile(f0_arr, 10)), 1) if len(f0_arr) else None,
            "p90": round(float(np.percentile(f0_arr, 90)), 1) if len(f0_arr) else None,
        },
        "spectral_features": {
            "mean_spectral_centroid_hz": round(float(np.mean(centroids)), 1),
            "mean_spectral_rolloff85_hz": round(float(np.mean(rolloffs)), 1),
            "mean_zero_crossing_rate": round(float(np.mean(zcr_vals)), 4),
        },
        "signal_quality_note": (
            "Clear speech signal" if snr_proxy_db >= 14.0 and speech_activity_ratio >= 0.45
            else "Moderate noise or frequent pauses; confidence should be calibrated cautiously"
        ),
        "llm_tokens_used": 0,
    }
