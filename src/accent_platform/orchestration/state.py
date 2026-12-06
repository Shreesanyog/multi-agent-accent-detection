"""LangGraph shared GraphState, private WorkerState, and custom merge reducers."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from accent_platform.contracts import (
    AccentReport,
    AgentResult,
    AnalysisMode,
    ChatMessage,
    Event,
    StrictModel,
    SupervisorPlan,
    TaskSpec,
)


def merge_messages(current: list[ChatMessage] | None, incoming: list[ChatMessage] | None) -> list[ChatMessage]:
    """Custom reducer: re-hydrate dicts from SQLite checkpoints and drop adjacent duplicate messages."""
    merged: list[ChatMessage] = []
    for item in [*(current or []), *(incoming or [])]:
        msg = item if isinstance(item, ChatMessage) else ChatMessage.model_validate(item)
        if merged and merged[-1].role == msg.role and merged[-1].content == msg.content:
            continue
        merged.append(msg)
    return merged


def merge_agent_results(current: list[AgentResult] | None, incoming: list[AgentResult] | None) -> list[AgentResult]:
    """Custom reducer: safely combine parallel worker outputs by upserting on `task_id`."""
    by_id: dict[str, AgentResult] = {}
    order: list[str] = []
    for item in [*(current or []), *(incoming or [])]:
        res = item if isinstance(item, AgentResult) else AgentResult.model_validate(item)
        if res.task_id not in by_id:
            order.append(res.task_id)
        by_id[res.task_id] = res
    return [by_id[tid] for tid in order]


def merge_events(current: list[Event] | None, incoming: list[Event] | None) -> list[Event]:
    """Custom reducer: deduplicate live timeline events by JSON payload while preserving chronological order."""
    merged: list[Event] = []
    seen: set[str] = set()
    for item in [*(current or []), *(incoming or [])]:
        ev = item if isinstance(item, Event) else Event.model_validate(item)
        key = ev.model_dump_json()
        if key not in seen:
            seen.add(key)
            merged.append(ev)
    return merged


class GraphState(StrictModel):
    """Master LangGraph state persisted in checkpoints.db across waves."""

    run_id: str = Field(description="Unique identifier for this workflow execution.")
    user_id: int = Field(description="Authenticated user ID owning this run.")
    thread_id: str = Field(description="Logical conversation thread ID in control.db.")
    request: str = Field(description="User's natural-language request and/or media URL.")
    media_url: str | None = Field(default=None, description="Optional explicit video/audio URL or sample:// URI.")
    analysis_mode: AnalysisMode = Field(
        default="english_and_hindi",
        description="Active language accent scope: 'english_and_hindi' or 'english_only'.",
    )
    messages: Annotated[list[ChatMessage], merge_messages] = Field(
        default_factory=list,
        description="Conversation history merged via custom adjacent-dedup reducer.",
    )
    plan: SupervisorPlan | None = Field(
        default=None,
        description="Dynamic DAG task plan created by the Supervisor Orchestrator.",
    )
    results: Annotated[list[AgentResult], merge_agent_results] = Field(
        default_factory=list,
        description="Parallel specialist task results merged by task_id via custom reducer.",
    )
    events: Annotated[list[Event], merge_events] = Field(
        default_factory=list,
        description="Ordered deduplicated timeline events streamed to the UI.",
    )
    final_report: AccentReport | None = Field(
        default=None,
        description="Final structured, explainable AccentReport produced by synthesis_node.",
    )
    iteration: int = Field(default=0, description="Planning iteration counter.")
    orchestration_status: Literal["initialized", "planned", "dispatching", "workers_joined", "completed", "partial", "failed"] = Field(
        default="initialized",
        description="Current lifecycle status of the LangGraph state machine.",
    )
    orchestration_error: str | None = Field(
        default=None,
        description="Top-level orchestration error if planning or synthesis failed.",
    )


class WorkerState(StrictModel):
    """Private execution slip handed to each parallel `worker` node via LangGraph `Send`."""

    task: TaskSpec = Field(description="The single TaskSpec assigned to this worker.")
    prior_results: list[AgentResult] = Field(
        default_factory=list,
        description="Read-only snapshot of completed/failed AgentResults from earlier waves.",
    )
    request: str = Field(description="Original user request.")
    media_url: str | None = Field(default=None, description="Optional explicit media URL.")
    analysis_mode: AnalysisMode = Field(default="english_and_hindi", description="Active language scope.")
    user_id: int = Field(description="Authenticated user ID.")
    thread_id: str = Field(description="Conversation thread ID.")
    run_id: str = Field(description="Current workflow run ID.")


class WorkerDispatch(WorkerState):
    """Serializable payload helper for LangGraph `Send('worker', payload)`."""

    def to_send_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="python")
