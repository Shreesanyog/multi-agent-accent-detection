"""Deterministic SSRF-safe URL validation and source classification tool."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from accent_platform.contracts import StrictModel
from accent_platform.security.url_guard import validate_media_source

NAME = "validate_media_url"
DESCRIPTION = (
    "Validate a public video/audio URL (YouTube, Loom, direct MP4/MP3/WAV) or registered "
    "`sample://<filename>` reference against SSRF and scheme security policies."
)


class Input(StrictModel):
    url: str = Field(
        min_length=3,
        description="Public HTTP/HTTPS video/audio URL (YouTube, Loom, MP4/WAV/MP3) or `sample://<filename>` reference.",
    )


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    samples_dir = context.runtime.samples_dir if context.runtime is not None else None
    return validate_media_source(arguments.url, samples_dir=samples_dir, resolve_dns=True)
