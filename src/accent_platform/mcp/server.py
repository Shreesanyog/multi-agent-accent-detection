"""In-process ToolServer with immutable ToolContext shared by Clients and FastMCP adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from accent_platform.tools.registry import get_tool


@dataclass(frozen=True)
class ToolContext:
    """Tamper-proof execution context bound to one run, user, and runtime workspace."""

    runtime: Any
    store: Any = None
    user_id: int | None = None


class ToolServer:
    """Validates every tool input against its Pydantic contract before execution."""

    def __init__(self, context: ToolContext) -> None:
        self.context = context

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        tool = get_tool(name)
        parsed = tool.Input.model_validate(arguments if arguments is not None else {})
        return tool.execute(self.context, parsed)
