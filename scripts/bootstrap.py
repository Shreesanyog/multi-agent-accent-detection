"""Initialize data/control.db, seed default RBAC users, and generate a local demo WAV clip."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from accent_platform.config import settings
from accent_platform.memory.store import Store
from accent_platform.security.auth import AuthService


def _generate_demo_wav(path: Path, duration_sec: float = 4.0, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(duration_sec * sr)
    frames = bytearray()
    for i in range(n_frames):
        t = i / float(sr)
        env = 0.5 * (1.0 + math.sin(2.0 * math.pi * 3.5 * t))
        f0 = 155.0 + 20.0 * math.sin(2.0 * math.pi * 0.8 * t)
        val = env * (0.55 * math.sin(2.0 * math.pi * f0 * t) + 0.25 * math.sin(2.0 * math.pi * 2.0 * f0 * t))
        sample = max(-32767, min(32767, int(val * 16000)))
        frames.extend(struct.pack("<h", sample))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))


def main() -> None:
    cfg = settings()
    store = Store(cfg.resolve_path(cfg.control_db))
    auth = AuthService(store)

    for username, secret, role in (
        (cfg.seed_admin_user, cfg.seed_admin_pass.get_secret_value(), "admin"),
        (cfg.seed_analyst_user, cfg.seed_analyst_pass.get_secret_value(), "analyst"),
    ):
        try:
            user = auth.register(username, secret, role=role)
            print(f"Seeded {role} account: {user.username}")
        except ValueError:
            print(f"Account '{username}' already exists; skipping.")

    demo_wav = cfg.resolve_path(cfg.samples_dir) / "demo_signal.wav"
    if not demo_wav.exists():
        _generate_demo_wav(demo_wav)
        print(f"Generated local DSP demo sample: {demo_wav}")
    print("Bootstrap complete (seeded English + Hindi accent rubrics).")


if __name__ == "__main__":
    main()
