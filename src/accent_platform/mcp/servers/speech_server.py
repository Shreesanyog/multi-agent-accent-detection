"""Standalone FastMCP streamable-http server for Speech & Caption tools (port 8202)."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from accent_platform.mcp.servers.common import default_server

mcp = FastMCP("accent-speech-server", host="127.0.0.1", port=8202, json_response=True)
_SERVER = default_server()


@mcp.tool()
def fetch_youtube_captions(url: str, max_seconds: float = 120.0) -> dict:
    return _SERVER.call("fetch_youtube_captions", {"url": url, "max_seconds": max_seconds})


@mcp.tool()
def detect_text_language(transcript: str) -> dict:
    return _SERVER.call("detect_text_language", {"transcript": transcript})


@mcp.tool()
def transcribe_audio_gemini(clip_id: str, fast_language_probe: bool = False) -> dict:
    return _SERVER.call("transcribe_audio_gemini", {"clip_id": clip_id, "fast_language_probe": fast_language_probe})


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
