"""Governed English & Hindi accent taxonomy lookup tool (backed by control.db)."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from accent_platform.contracts import StrictModel

NAME = "search_accent_lexicon"
DESCRIPTION = (
    "Query the governed enterprise accent rubric (both English AND Hindi regional accents, "
    "phonetic signatures, lexical cues, and confusable accent pairs) stored in control.db."
)


class Input(StrictModel):
    query: str = Field(
        default="",
        description="Optional keyword filter (e.g., 'rhotic', 'Indian', 'British', 'Bihari', 'Haryanvi', 'Punjabi'). Leave empty for all categories.",
    )
    language_family: str = Field(
        default="",
        description="Optional language filter: 'english', 'hindi', or '' for both.",
    )


def execute(context: Any, arguments: Input) -> dict[str, Any]:
    if context.store is None:
        raise RuntimeError("Store is unavailable in ToolContext.")
    entries = context.store.list_accent_rubric(query=arguments.query, language_family=arguments.language_family)
    return {"count": len(entries), "rubric": entries}
