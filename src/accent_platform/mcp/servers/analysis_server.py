"""Standalone FastMCP streamable-http server for Acoustic DSP, Lexical & Audit tools (port 8203)."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from accent_platform.mcp.servers.common import default_server

mcp = FastMCP("accent-analysis-server", host="127.0.0.1", port=8203, json_response=True)
_SERVER = default_server()


@mcp.tool()
def analyze_lexical_markers(transcript: str, language_family: str = "auto") -> dict:
    return _SERVER.call("analyze_lexical_markers", {"transcript": transcript, "language_family": language_family})


@mcp.tool()
def extract_acoustic_features(clip_id: str) -> dict:
    return _SERVER.call("extract_acoustic_features", {"clip_id": clip_id})


@mcp.tool()
def search_accent_lexicon(query: str = "", language_family: str = "") -> dict:
    return _SERVER.call("search_accent_lexicon", {"query": query, "language_family": language_family})


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
