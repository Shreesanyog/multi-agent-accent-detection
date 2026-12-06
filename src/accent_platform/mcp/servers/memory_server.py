"""Standalone FastMCP streamable-http server for Memory tools (port 8204)."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from accent_platform.mcp.servers.common import default_server

mcp = FastMCP("accent-memory-server", host="127.0.0.1", port=8204, json_response=True)


@mcp.tool()
def search_memory(namespace: str = "accent_preferences", query: str = "") -> dict:
    return default_server(user_id=None).call("search_memory", {"namespace": namespace, "query": query})


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
