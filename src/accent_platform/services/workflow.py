"""Workflow entrypoint wiring LangGraph, Gemini 2.5 Flash (thinking_budget=0), MCP Clients, SqliteSaver, and OTel."""

from __future__ import annotations

import os
import sqlite3
import uuid
from typing import Any, Callable

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver

from accent_platform.agents.registry import build as build_agents
from accent_platform.config import settings
from accent_platform.contracts import AnalysisMode, ChatMessage, User
from accent_platform.mcp.clients import Clients
from accent_platform.memory.store import Store
from accent_platform.orchestration.graph import build_graph
from accent_platform.orchestration.orchestrator import SupervisorOrchestrator
from accent_platform.orchestration.state import GraphState
from accent_platform.security.auth import require_permission
from accent_platform.services.budget import RunBudget
from accent_platform.services.tracing import LocalTracing, TracedModel
from accent_platform.tools.runtime import MediaRuntime


def _build_chat_model(model_name: str, api_key: str, timeout_seconds: int, thinking_budget: int) -> ChatGoogleGenerativeAI:
    """Instantiate ChatGoogleGenerativeAI with thinking_budget=0 for fast, non-504 structured tool loops."""
    os.environ.setdefault("GOOGLE_API_KEY", api_key)
    os.environ.setdefault("GEMINI_API_KEY", api_key)

    attempts = [
        {"model": model_name, "api_key": api_key, "temperature": 0.0, "max_retries": 1, "timeout": timeout_seconds, "thinking_budget": thinking_budget},
        {"model": model_name, "google_api_key": api_key, "temperature": 0.0, "max_retries": 1, "timeout": timeout_seconds, "thinking_budget": thinking_budget},
        {"model": model_name, "api_key": api_key, "temperature": 0.0, "max_retries": 1, "timeout": timeout_seconds},
        {"model": model_name, "google_api_key": api_key, "temperature": 0.0, "max_retries": 1, "timeout": timeout_seconds},
    ]
    last_err: Exception | None = None
    for kwargs in attempts:
        try:
            return ChatGoogleGenerativeAI(**kwargs)
        except TypeError as exc:
            last_err = exc
    raise last_err or RuntimeError("Failed to initialize ChatGoogleGenerativeAI.")


class Workflow:
    """Executes one authenticated, traced, cost-guarded Multi-Agent Accent Detection run."""

    def __init__(
        self,
        user: User,
        store: Store | None = None,
        analysis_mode: AnalysisMode | None = None,
    ) -> None:
        require_permission(user, "analyze_media")
        cfg = settings()
        if cfg.mcp_mode != "inprocess":
            raise ValueError(
                "Only MCP_MODE=inprocess is enabled in this workflow; configure Bearer token auth before using remote MCP transport."
            )
        api_key = cfg.gemini_api_key.get_secret_value().strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing in .env. Please add your Gemini API key before running analysis.")

        self.cfg = cfg
        self.user = user
        self.analysis_mode: AnalysisMode = analysis_mode or cfg.default_analysis_mode
        self.run_id = f"run_{uuid.uuid4().hex[:12]}"
        self.store = store or Store(cfg.resolve_path(cfg.control_db))
        self.budget = RunBudget(
            max_audio_calls=cfg.max_audio_llm_calls_per_run,
            max_estimated_cost_usd=cfg.max_estimated_cost_usd_per_run,
        )
        self.tracing = LocalTracing(self.store, user.id, self.run_id)
        self.runtime = MediaRuntime(
            run_id=self.run_id,
            cache_dir=cfg.resolve_path(cfg.media_cache_dir),
            samples_dir=cfg.resolve_path(cfg.samples_dir),
            gemini_api_key=api_key,
            primary_model=cfg.primary_model,
            analysis_mode=self.analysis_mode,
            phonetics_thinking_budget=cfg.phonetics_thinking_budget,
            max_audio_sample_seconds=cfg.max_audio_sample_seconds,
            fast_language_probe_seconds=cfg.fast_language_probe_seconds,
            max_download_mb=cfg.max_download_mb,
            media_timeout_seconds=cfg.media_timeout_seconds,
            budget=self.budget,
        )
        self.clients = Clients(self.runtime, self.store, user.id, self.tracing)

        effective_timeout = max(int(cfg.model_timeout_seconds), 60)
        raw_model = _build_chat_model(
            model_name=cfg.primary_model,
            api_key=api_key,
            timeout_seconds=effective_timeout,
            thinking_budget=cfg.thinking_budget,
        )
        self.model = TracedModel(raw_model, tracing=self.tracing, budget=self.budget, max_attempts=3, backoff_base_seconds=1.5)
        self.orchestrator = SupervisorOrchestrator(self.model)
        self.agents = build_agents(self.model, self.clients, max_calls=cfg.max_tool_calls_per_agent)

        ckpt_path = cfg.resolve_path(cfg.checkpoints_db)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        self._ckpt_conn = sqlite3.connect(str(ckpt_path), check_same_thread=False)
        self.checkpointer = SqliteSaver(self._ckpt_conn)
        self.graph = build_graph(
            orchestrator=self.orchestrator,
            agents=self.agents,
            model=self.model,
            store=self.store,
            checkpointer=self.checkpointer,
            tracing=self.tracing,
            budget=self.budget,
        )

    def run(
        self,
        request: str,
        thread_id: str,
        media_url: str | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        history = self.store.list_messages(self.user.id, thread_id, limit=12)
        user_msg = ChatMessage(
            role="user",
            content=request if not media_url or media_url in request else f"{request}\nMedia: {media_url}",
        )
        self.store.append_message(self.user.id, thread_id, user_msg)

        initial_state = GraphState(
            run_id=self.run_id,
            user_id=self.user.id,
            thread_id=thread_id,
            request=request,
            media_url=media_url.strip() if media_url else None,
            analysis_mode=self.analysis_mode,
            messages=[*history, user_msg],
        )

        checkpoint_id = f"{self.user.id}:{thread_id}:{uuid.uuid4().hex[:10]}"
        config = {"configurable": {"thread_id": checkpoint_id}}

        final_state: Any = initial_state
        with self.tracing.span("workflow.run"):
            for mode, chunk in self.graph.stream(initial_state, config=config, stream_mode=["updates", "values"]):
                if mode == "updates" and on_event is not None and isinstance(chunk, dict):
                    for node_name, update in chunk.items():
                        if isinstance(update, dict) and update.get("events"):
                            for ev in update["events"]:
                                ev_dict = ev.model_dump(mode="json") if hasattr(ev, "model_dump") else dict(ev)
                                on_event({"node": node_name, **ev_dict})
                elif mode == "values":
                    final_state = chunk

        state_obj = final_state if isinstance(final_state, GraphState) else GraphState.model_validate(final_state)
        report = state_obj.final_report
        budget_snap = self.budget.snapshot()

        if report is not None:
            assistant_summary = (
                f"**{report.title}** — Detected: **{report.detected_accent}** "
                f"({int(report.confidence_score * 100)}% confidence | Language: {report.detected_language}).\n\n"
                f"{report.summary}"
            )
            self.store.append_message(self.user.id, thread_id, ChatMessage(role="assistant", content=assistant_summary))
            self.store.record_analysis_run(
                run_id=self.run_id,
                user_id=self.user.id,
                thread_id=thread_id,
                media_source=report.media_source or (media_url or "N/A"),
                detected_language=report.detected_language,
                detected_accent=report.detected_accent,
                confidence_score=report.confidence_score,
                status=state_obj.orchestration_status,
                estimated_cost_usd=float(budget_snap.get("estimated_cost_usd", 0.0)),
                report=report.model_dump(mode="json"),
            )

        traces = self.store.get_traces(self.user.id, run_id=self.run_id, limit=200)
        return {
            "run_id": self.run_id,
            "state": state_obj.model_dump(mode="json"),
            "report": report.model_dump(mode="json") if report else None,
            "budget": budget_snap,
            "traces": traces,
        }

    def close(self) -> None:
        self.tracing.close()
        self.runtime.cleanup()
        try:
            self._ckpt_conn.close()
        except Exception:
            pass
