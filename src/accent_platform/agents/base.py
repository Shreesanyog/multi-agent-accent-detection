"""Dynamic ReAct SpecialistAgent base class with completion-evidence validation."""

from __future__ import annotations

import json
import time
from typing import Any

from accent_platform.contracts import AgentName, AgentResult, TaskSpec, ToolChoice
from accent_platform.tools.registry import describe, normalize_arguments


def _compact_json(data: Any, max_chars: int = 8000) -> str:
    text = json.dumps(data, ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "... [truncated]"


class SpecialistAgent:
    """Base class for dynamic tool-selecting specialist agents."""

    name: AgentName = "media_intake"
    mission: str = ""
    allowed_tools: list[str] = []

    def __init__(self, model: Any, clients: Any, max_calls: int = 6) -> None:
        self.model = model
        self.clients = clients
        self.max_calls = max_calls

    def extra_instructions(self) -> str:
        return ""

    def validate_completion(
        self,
        task: TaskSpec,
        prior_results: list[AgentResult],
        evidence: list[dict[str, Any]],
        final_output: dict[str, Any],
    ) -> str | None:
        return None

    def enrich_final_output(
        self,
        evidence: list[dict[str, Any]],
        merged_output: dict[str, Any],
    ) -> dict[str, Any]:
        return merged_output

    def run(self, task: TaskSpec, prior_results: list[AgentResult]) -> AgentResult:
        evidence: list[dict[str, Any]] = []
        calls: list[dict[str, Any]] = []
        last_error: str | None = None
        tool_guide = (
            describe(self.allowed_tools)
            if self.allowed_tools
            else "No tools available; synthesize strictly from prior_results."
        )

        # Strip verbose security_checks from prior_payload so every ReAct step is fast and lean
        prior_payload = []
        for r in prior_results:
            clean_out = dict(r.output) if isinstance(r.output, dict) else {}
            clean_out.pop("security_checks", None)
            prior_payload.append(
                {
                    "task_id": r.task_id,
                    "agent": r.agent,
                    "status": r.status,
                    "summary": r.summary,
                    "output": clean_out,
                    "error": r.error,
                }
            )

        for step in range(1, self.max_calls + 1):
            prompt = (
                f"You are the `{self.name}` specialist agent in an enterprise Multi-Agent Accent Detection System (English + Hindi capable).\n"
                f"Mission: {self.mission}\n"
                f"Assigned objective: {task.objective}\n"
                f"Task context: {task.context or 'None'}\n"
                f"Step {step} of {self.max_calls}.\n\n"
                f"Domain Decision Guidelines:\n{self.extra_instructions() or 'Choose tools thoughtfully and stop as soon as objective is fulfilled.'}\n\n"
                f"Available Allowed Tools:\n{tool_guide}\n\n"
                f"Prior Wave Results:\n{_compact_json(prior_payload, 7000)}\n\n"
                f"Observations Gathered So Far In This Task:\n{_compact_json(evidence, 7000)}\n\n"
                f"Last Error (if any): {last_error or 'None'}\n\n"
                "Rules:\n"
                "1. Decide dynamically whether to call ONE allowed tool next or finish (`complete=true`).\n"
                "2. Never invent tool outputs, transcripts, timestamps, phonetic cues, or accent scores.\n"
                "3. Do NOT repeat an identical tool call that already succeeded.\n"
                "4. When `complete=true`, put all structured findings, clip_id, transcript, language_family, metrics, or verdicts inside `final_output`."
            )

            try:
                choice = self.model.with_structured_output(ToolChoice).invoke(prompt)
                if not isinstance(choice, ToolChoice):
                    choice = ToolChoice.model_validate(choice)
            except Exception as exc:
                return AgentResult(
                    task_id=task.id,
                    agent=self.name,
                    status="failed",
                    summary=f"{self.name} model decision failed.",
                    output={"observations": evidence},
                    tool_calls=calls,
                    error=f"{type(exc).__name__}: {exc}",
                )

            if choice.complete:
                merged_output = dict(choice.final_output) if isinstance(choice.final_output, dict) else {}
                rejection = self.validate_completion(task, prior_results, evidence, merged_output)
                if rejection and step < self.max_calls:
                    last_error = rejection
                    calls.append(
                        {
                            "step": step,
                            "tool": "complete_rejected",
                            "thought": choice.thought,
                            "arguments": {},
                            "status": "blocked",
                            "error": rejection,
                        }
                    )
                    continue

                collected_checks = []
                for item in evidence:
                    res = item.get("result")
                    if isinstance(res, dict) and isinstance(res.get("security_checks"), list):
                        collected_checks.extend(res["security_checks"])
                if collected_checks and "security_checks" not in merged_output:
                    merged_output["security_checks"] = collected_checks
                merged_output = self.enrich_final_output(evidence, merged_output)
                if not merged_output and evidence:
                    merged_output = {"observations": evidence}
                return AgentResult(
                    task_id=task.id,
                    agent=self.name,
                    status="completed",
                    summary=choice.summary or choice.thought,
                    output=merged_output,
                    tool_calls=calls,
                )

            if not choice.tool_name or choice.tool_name not in self.allowed_tools:
                last_error = f"Unauthorized or missing tool selection '{choice.tool_name}'. Allowed: {self.allowed_tools}."
                calls.append(
                    {
                        "step": step,
                        "tool": choice.tool_name or "none",
                        "thought": choice.thought,
                        "arguments": choice.arguments,
                        "status": "blocked",
                        "error": last_error,
                    }
                )
                continue

            t0 = time.perf_counter()
            try:
                normalized = normalize_arguments(choice.tool_name, choice.arguments)
                result = self.clients.call(choice.tool_name, normalized)
                duration_ms = round((time.perf_counter() - t0) * 1000, 1)
                calls.append(
                    {
                        "step": step,
                        "tool": choice.tool_name,
                        "thought": choice.thought,
                        "arguments": normalized,
                        "status": "completed",
                        "duration_ms": duration_ms,
                    }
                )
                evidence.append({"tool": choice.tool_name, "arguments": normalized, "result": result})
                last_error = None
            except Exception as exc:
                duration_ms = round((time.perf_counter() - t0) * 1000, 1)
                last_error = f"{type(exc).__name__}: {exc}"
                calls.append(
                    {
                        "step": step,
                        "tool": choice.tool_name,
                        "thought": choice.thought,
                        "arguments": choice.arguments,
                        "status": "failed",
                        "duration_ms": duration_ms,
                        "error": last_error,
                    }
                )
                evidence.append({"tool": choice.tool_name, "error": last_error})

        return AgentResult(
            task_id=task.id,
            agent=self.name,
            status="failed",
            summary=f"{self.name} exhausted its {self.max_calls}-step tool budget.",
            output={"observations": evidence},
            tool_calls=calls,
            error=last_error or "Tool-call budget exhausted.",
        )
