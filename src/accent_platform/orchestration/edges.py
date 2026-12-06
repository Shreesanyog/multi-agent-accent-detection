"""Deterministic LangGraph conditional routing and parallel wave dispatching via `Send`."""

from __future__ import annotations

from typing import Any, Mapping

from langgraph.types import Send

from accent_platform.orchestration.state import GraphState, WorkerDispatch


def _state(value: GraphState | Mapping[str, Any]) -> GraphState:
    if isinstance(value, GraphState):
        return value
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="python")
    return GraphState.model_validate(dict(value))


def _sets(graph_state: GraphState) -> tuple[set[str], set[str], set[str]]:
    terminal = {r.task_id for r in graph_state.results}
    completed = {r.task_id for r in graph_state.results if r.status == "completed"}
    failed = {r.task_id for r in graph_state.results if r.status == "failed"}
    return terminal, completed, failed


def route_after_supervisor(state: GraphState | Mapping[str, Any]) -> str:
    graph_state = _state(state)
    return "synthesis" if graph_state.orchestration_status == "failed" or graph_state.plan is None else "dispatch"


def dispatch_ready_workers(state: GraphState | Mapping[str, Any]) -> str | list[Send]:
    graph_state = _state(state)
    if graph_state.plan is None:
        return "synthesis"
    terminal, completed, failed = _sets(graph_state)
    ready = [
        task
        for task in graph_state.plan.tasks
        if task.id not in terminal
        and set(task.depends_on).issubset(completed)
        and not (set(task.depends_on) & failed)
    ]
    if not ready:
        return "synthesis"
    return [
        Send(
            "worker",
            WorkerDispatch(
                task=task,
                prior_results=list(graph_state.results),
                request=graph_state.request,
                media_url=graph_state.media_url,
                analysis_mode=graph_state.analysis_mode,
                user_id=graph_state.user_id,
                thread_id=graph_state.thread_id,
                run_id=graph_state.run_id,
            ).to_send_payload(),
        )
        for task in ready
    ]


def route_after_join(state: GraphState | Mapping[str, Any]) -> str:
    graph_state = _state(state)
    if graph_state.plan is None:
        return "synthesis"
    terminal, completed, failed = _sets(graph_state)
    if {task.id for task in graph_state.plan.tasks}.issubset(terminal):
        return "synthesis"
    has_ready = any(
        task.id not in terminal
        and set(task.depends_on).issubset(completed)
        and not (set(task.depends_on) & failed)
        for task in graph_state.plan.tasks
    )
    return "dispatch" if has_ready else "synthesis"
