"""Authenticated in-process tool client bound to one user, run workspace, and OTel tracer."""

from __future__ import annotations

from typing import Any

from accent_platform.mcp.server import ToolContext, ToolServer
from accent_platform.tools.registry import registered_tools


class Clients:
    """Single client interface used by all specialist agents."""

    def __init__(self, runtime: Any, store: Any, user_id: int, tracing: Any = None) -> None:
        self.tracing = tracing
        self.server = ToolServer(ToolContext(runtime=runtime, store=store, user_id=user_id))

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        if self.tracing is not None:
            safe_name = name if name in registered_tools() else "unknown"
            with self.tracing.span(f"tool.{safe_name}"):
                return self.server.call(name, arguments)
        return self.server.call(name, arguments)
