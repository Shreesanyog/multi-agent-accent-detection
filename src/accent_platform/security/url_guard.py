"""SSRF-safe URL validator and media source classifier.

Blocks private, loopback, link-local, cloud-metadata IPs, and non-HTTP(S) schemes.
Allows registered local demo samples strictly inside the configured samples directory.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "music.youtube.com",
}

LOOM_HOSTS = {
    "loom.com",
    "www.loom.com",
    "cdn.loom.com",
}

DIRECT_MEDIA_EXTENSIONS = (".mp4", ".mp3", ".wav", ".m4a", ".webm", ".ogg", ".flac", ".mov")


def extract_youtube_video_id(url: str) -> str | None:
    """Extract the 11-character YouTube video ID from standard, short, or shorts URLs."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
        return vid if re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) else None
    if host in YOUTUBE_HOSTS:
        if parsed.path.startswith("/watch"):
            qs = parse_qs(parsed.query)
            vid = (qs.get("v") or [""])[0]
            return vid if re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) else None
        for prefix in ("/shorts/", "/embed/", "/live/"):
            if parsed.path.startswith(prefix):
                vid = parsed.path[len(prefix):].split("/")[0]
                return vid if re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) else None
    return None


def _is_forbidden_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_media_source(
    source: str,
    samples_dir: Path | None = None,
    resolve_dns: bool = True,
) -> dict[str, Any]:
    """Validate a public video/audio URL or a registered local sample URI (`sample://<filename>`)."""
    raw = source.strip()
    if not raw:
        raise ValueError("Media URL or sample reference cannot be empty.")

    checks: list[dict[str, str]] = []

    if raw.startswith("sample://"):
        if samples_dir is None:
            raise PermissionError("Local sample directory is not configured.")
        filename = raw[len("sample://"):].strip()
        if not filename or "/" in filename or "\\" in filename or ".." in filename:
            raise PermissionError("Path traversal blocked in sample reference.")
        candidate = (samples_dir.resolve() / filename).resolve()
        if candidate.parent != samples_dir.resolve() or not candidate.exists():
            raise ValueError(f"Registered sample '{filename}' was not found in samples directory.")
        checks.append({
            "control": "Local sample confinement",
            "outcome": "Passed",
            "evidence": f"Resolved strictly inside {samples_dir.name}/ with no path traversal.",
        })
        return {
            "valid": True,
            "normalized_url": raw,
            "source_type": "local_sample",
            "local_path": str(candidate),
            "host": "local_sample",
            "video_id": None,
            "security_checks": checks,
        }

    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise PermissionError(f"Unsupported URL scheme '{parsed.scheme}'. Only http and https are allowed.")
    checks.append({"control": "URL scheme allowlist", "outcome": "Passed", "evidence": f"Scheme '{parsed.scheme}' allowed."})

    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("URL must include a valid hostname.")
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local") or host.endswith(".internal"):
        raise PermissionError(f"SSRF guard blocked internal hostname '{host}'.")

    try:
        if _is_forbidden_ip(host):
            raise PermissionError(f"SSRF guard blocked non-public IP address '{host}'.")
    except ValueError:
        pass

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            resolved_ips = sorted({info[4][0] for info in infos})
            for ip_str in resolved_ips:
                if _is_forbidden_ip(ip_str):
                    raise PermissionError(f"SSRF guard blocked host '{host}' resolving to private/internal IP {ip_str}.")
            checks.append({"control": "SSRF DNS IP verification", "outcome": "Passed", "evidence": f"Resolved {host} to public IP(s) only."})
        except socket.gaierror:
            checks.append({"control": "SSRF hostname check", "outcome": "Enforced", "evidence": f"Hostname '{host}' passed static SSRF rules (DNS deferred to stdlib urllib/proxy)."})
    else:
        checks.append({"control": "SSRF hostname check", "outcome": "Passed", "evidence": f"Hostname '{host}' passed static SSRF validation."})

    video_id = extract_youtube_video_id(raw)
    path_lower = parsed.path.lower()
    if host in YOUTUBE_HOSTS and video_id:
        source_type = "youtube"
    elif host in LOOM_HOSTS:
        source_type = "loom"
    elif any(path_lower.endswith(ext) for ext in DIRECT_MEDIA_EXTENSIONS):
        source_type = "direct_media"
    else:
        source_type = "generic_public_url"

    checks.append({"control": "Media source classification", "outcome": "Passed", "evidence": f"Classified as '{source_type}' ({host})."})

    return {
        "valid": True,
        "normalized_url": raw,
        "source_type": source_type,
        "local_path": None,
        "host": host,
        "video_id": video_id,
        "security_checks": checks,
    }
