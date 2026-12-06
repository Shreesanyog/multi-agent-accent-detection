"""Standalone FastMCP streamable-http server for Media Intake tools (port 8201)."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from accent_platform.mcp.servers.common import default_server

mcp = FastMCP("accent-media-server", host="127.0.0.1", port=8201, json_response=True)
_SERVER = default_server()


@mcp.tool()
def validate_media_url(url: str) -> dict:
    return _SERVER.call("validate_media_url", {"url": url})


@mcp.tool()
def probe_media_metadata(url: str) -> dict:
    return _SERVER.call("probe_media_metadata", {"url": url})


@mcp.tool()
def extract_audio_clip(url: str, start_seconds: float = 0.0, duration_seconds: float = 45.0) -> dict:
    return _SERVER.call(
        "extract_audio_clip",
        {"url": url, "start_seconds": start_seconds, "duration_seconds": duration_seconds},
    )


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
