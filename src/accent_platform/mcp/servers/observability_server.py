"""Standalone FastMCP streamable-http server for Observability tools (port 8205)."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from accent_platform.mcp.servers.common import default_server

mcp = FastMCP("accent-observability-server", host="127.0.0.1", port=8205, json_response=True)


@mcp.tool()
def get_traces(limit: int = 30) -> dict:
    return default_server(user_id=None).call("get_traces", {"limit": limit})


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
