"""LangGraph StateGraph assembly with OpenTelemetry instrumentation and blocked-task spans."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from accent_platform.orchestration.edges import (
    dispatch_ready_workers,
    route_after_join,
    route_after_supervisor,
)
from accent_platform.orchestration.nodes import GraphNodes
from accent_platform.orchestration.state import GraphState, WorkerState


def dispatch_node(state: GraphState | dict[str, Any]) -> dict[str, Any]:
    return {"orchestration_status": "dispatching"}


def build_graph(
    orchestrator: Any,
    agents: dict[str, Any],
    model: Any,
    store: Any,
    checkpointer: Any,
    tracing: Any = None,
    budget: Any = None,
):
    nodes = GraphNodes(orchestrator=orchestrator, agents=agents, model=model, store=store, budget=budget)

    def instrument(name: str, handler: Any) -> Any:
        if tracing is None:
            return handler

        def traced(state: Any) -> dict[str, Any]:
            label = name
            if name == "worker":
                task = nodes._worker_state(state).task
                label = f"agent.{task.agent}"
            with tracing.span(label) as span:
                update = handler(state)
                results = update.get("results", [])
                if any(r.status == "failed" for r in results):
                    span.set_attribute("app.outcome", "error")
                elif update.get("orchestration_status") in ("failed", "partial"):
                    span.set_attribute("app.outcome", update["orchestration_status"])
                if name == "synthesis":
                    graph_state = nodes._graph_state(state)
                    if graph_state.plan:
                        ran_ids = {r.task_id for r in graph_state.results}
                        for task in graph_state.plan.tasks:
                            if task.id not in ran_ids:
                                with tracing.span(f"agent.{task.agent}") as blocked:
                                    blocked.set_attribute("app.outcome", "blocked")
                return update

        return traced

    graph = StateGraph(GraphState)
    graph.add_node("supervisor", instrument("supervisor", nodes.supervisor_node))
    graph.add_node("dispatch", instrument("dispatch", dispatch_node))
    graph.add_node("worker", instrument("worker", nodes.worker_node), input_schema=WorkerState)
    graph.add_node("join", instrument("join", nodes.join_node))
    graph.add_node("synthesis", instrument("synthesis", nodes.synthesis_node))

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", route_after_supervisor, {"dispatch": "dispatch", "synthesis": "synthesis"})
    graph.add_conditional_edges("dispatch", dispatch_ready_workers, ["worker", "synthesis"])
    graph.add_edge("worker", "join")
    graph.add_conditional_edges("join", route_after_join, {"dispatch": "dispatch", "synthesis": "synthesis"})
    graph.add_edge("synthesis", END)
    return graph.compile(checkpointer=checkpointer)
