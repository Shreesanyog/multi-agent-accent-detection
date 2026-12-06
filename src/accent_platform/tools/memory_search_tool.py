"""User-scoped durable memory search tool (backed by control.db)."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from accent_platform.contracts import StrictModel

NAME = "search_memory"
DESCRIPTION = "Search the current authenticated user's durable accent analysis preferences and prior context."


class Input(StrictModel):
    namespace: str = Field(default="accent_preferences", description="Memory namespace to search.")
    query: str = Field(default="", description="Optional substring filter across keys and values.")
    limit: int = Field(default=10, ge=1, le=50, description="Maximum number of memory entries to return.")


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    if context.store is None or context.user_id is None:
        raise PermissionError("Authenticated user context is required to search memory.")
    items = context.store.search_memory(
        user_id=context.user_id,
        namespace=arguments.namespace,
        query=arguments.query,
        limit=arguments.limit,
    )
    return {"count": len(items), "items": items}
