"""Per-run Gemini 2.5 Flash quota, audio-call, and USD cost guardrail tracker."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

TEXT_INPUT_USD_PER_1M = 0.30
AUDIO_INPUT_USD_PER_1M = 1.00
TEXT_OUTPUT_USD_PER_1M = 2.50
AUDIO_TOKENS_PER_SECOND = 32


@dataclass
class RunBudget:
    """Thread-safe cost & audio-call meter bound to a single workflow execution."""

    max_audio_calls: int = 2
    max_estimated_cost_usd: float = 0.05
    text_llm_calls: int = 0
    audio_llm_calls: int = 0
    audio_seconds_billed: float = 0.0
    text_input_tokens: int = 0
    audio_input_tokens: int = 0
    output_tokens: int = 0
    call_log: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def check_audio_call_allowed(self, audio_seconds: float) -> None:
        with self._lock:
            if self.audio_llm_calls >= self.max_audio_calls:
                raise PermissionError(
                    f"Audio LLM budget exceeded: already used {self.audio_llm_calls}/{self.max_audio_calls} multimodal audio calls in this run."
                )
            projected_tokens = int(audio_seconds * AUDIO_TOKENS_PER_SECOND)
            projected_cost = self._compute_cost_unlocked(extra_audio_tokens=projected_tokens)
            if projected_cost > self.max_estimated_cost_usd:
                raise PermissionError(
                    f"Cost guardrail exceeded: projected run cost ${projected_cost:.4f} > limit ${self.max_estimated_cost_usd:.4f}."
                )

    def record_text_call(self, label: str, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            self.text_llm_calls += 1
            self.text_input_tokens += max(0, int(input_tokens))
            self.output_tokens += max(0, int(output_tokens))
            self.call_log.append(
                {
                    "kind": "text",
                    "label": label,
                    "input_tokens": int(input_tokens),
                    "output_tokens": int(output_tokens),
                }
            )

    def record_audio_call(
        self,
        label: str,
        audio_seconds: float,
        input_tokens: int | None = None,
        output_tokens: int = 0,
    ) -> None:
        with self._lock:
            self.audio_llm_calls += 1
            self.audio_seconds_billed += max(0.0, float(audio_seconds))
            a_tokens = int(input_tokens) if input_tokens is not None else int(audio_seconds * AUDIO_TOKENS_PER_SECOND)
            self.audio_input_tokens += max(0, a_tokens)
            self.output_tokens += max(0, int(output_tokens))
            self.call_log.append(
                {
                    "kind": "audio",
                    "label": label,
                    "audio_seconds": round(float(audio_seconds), 2),
                    "audio_tokens": a_tokens,
                    "output_tokens": int(output_tokens),
                }
            )

    def _compute_cost_unlocked(self, extra_audio_tokens: int = 0) -> float:
        text_in = (self.text_input_tokens / 1_000_000) * TEXT_INPUT_USD_PER_1M
        audio_in = ((self.audio_input_tokens + extra_audio_tokens) / 1_000_000) * AUDIO_INPUT_USD_PER_1M
        out = (self.output_tokens / 1_000_000) * TEXT_OUTPUT_USD_PER_1M
        return round(text_in + audio_in + out, 6)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            est_cost = self._compute_cost_unlocked()
            return {
                "text_llm_calls": self.text_llm_calls,
                "audio_llm_calls": self.audio_llm_calls,
                "max_audio_calls": self.max_audio_calls,
                "audio_seconds_billed": round(self.audio_seconds_billed, 2),
                "text_input_tokens": self.text_input_tokens,
                "audio_input_tokens": self.audio_input_tokens,
                "output_tokens": self.output_tokens,
                "estimated_cost_usd": est_cost,
                "max_estimated_cost_usd": self.max_estimated_cost_usd,
                "within_budget": est_cost <= self.max_estimated_cost_usd and self.audio_llm_calls <= self.max_audio_calls,
            }
