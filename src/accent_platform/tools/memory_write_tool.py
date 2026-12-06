"""User-scoped durable memory write tool (backed by control.db)."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from accent_platform.contracts import StrictModel

NAME = "write_memory"
DESCRIPTION = "Persist a non-sensitive analytical preference or note in the current authenticated user's memory."


class Input(StrictModel):
    namespace: str = Field(default="accent_preferences", description="Memory namespace.")
    key: str = Field(min_length=2, max_length=100, description="Unique key name within the namespace.")
    value: Any = Field(description="Non-sensitive JSON-serializable value to remember.")


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    if context.store is None or context.user_id is None:
        raise PermissionError("Authenticated user context is required to write memory.")
    return context.store.write_memory(
        user_id=context.user_id,
        namespace=arguments.namespace,
        key=arguments.key,
        value=arguments.value,
    )
