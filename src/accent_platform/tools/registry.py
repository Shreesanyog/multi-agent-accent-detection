"""Single source of truth mapping all 15 tool names to their modules and JSON schemas."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from accent_platform.tools import (
    accent_lexicon_tool,
    acoustic_dsp_tool,
    audio_extraction_tool,
    budget_tool,
    evidence_audit_tool,
    gemini_phonetics_tool,
    gemini_stt_tool,
    language_detection_tool,
    lexical_analysis_tool,
    media_probe_tool,
    memory_search_tool,
    memory_write_tool,
    observability_tool,
    url_validation_tool,
    youtube_captions_tool,
)

TOOLS: dict[str, ModuleType] = {
    tool.NAME: tool
    for tool in (
        url_validation_tool,
        media_probe_tool,
        audio_extraction_tool,
        youtube_captions_tool,
        gemini_stt_tool,
        language_detection_tool,
        lexical_analysis_tool,
        acoustic_dsp_tool,
        gemini_phonetics_tool,
        accent_lexicon_tool,
        evidence_audit_tool,
        memory_search_tool,
        memory_write_tool,
        observability_tool,
        budget_tool,
    )
}


def get_tool(name: str) -> ModuleType:
    if name not in TOOLS:
        raise KeyError(f"Unknown tool: {name}")
    return TOOLS[name]


def tool_definition(name: str) -> dict[str, Any]:
    tool = get_tool(name)
    return {
        "name": tool.NAME,
        "description": tool.DESCRIPTION,
        "parameters": tool.Input.model_json_schema(),
    }


def definitions(names: list[str] | tuple[str, ...] | set[str]) -> list[dict[str, Any]]:
    return [tool_definition(name) for name in names]


def describe(names: list[str] | tuple[str, ...] | set[str] | None = None) -> str:
    selected = list(TOOLS) if names is None else list(names)
    lines = []
    for name in selected:
        definition = tool_definition(name)
        schema = definition["parameters"]
        required = set(schema.get("required", []))
        props = schema.get("properties", {})
        if props:
            arg_parts = []
            for key, meta in props.items():
                kind = meta.get("type", "value")
                req = "required" if key in required else "optional"
                desc = meta.get("description", "")
                arg_parts.append(f"{key}: {kind} ({req}) — {desc}" if desc else f"{key}: {kind} ({req})")
            arguments = "; ".join(arg_parts)
        else:
            arguments = "no arguments"
        lines.append(f"- {name}: {definition['description']} Arguments: [{arguments}]")
    return "\n".join(lines)


def normalize_arguments(name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    return (
        get_tool(name)
        .Input.model_validate(arguments if arguments is not None else {})
        .model_dump(mode="python")
    )


def registered_tools() -> tuple[str, ...]:
    return tuple(TOOLS)
