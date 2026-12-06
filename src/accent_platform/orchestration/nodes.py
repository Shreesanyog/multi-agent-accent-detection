"""LangGraph workstation nodes: supervisor, dynamic worker, wave join, and anti-hallucination synthesis."""

from __future__ import annotations

import json
from typing import Any, Mapping

from accent_platform.contracts import (
    AccentHypothesis,
    AccentReport,
    AgentResult,
    Event,
    EvidenceItem,
)
from accent_platform.orchestration.state import GraphState, WorkerState


class GraphNodes:
    """Container holding dependencies for all LangGraph execution nodes."""

    def __init__(self, orchestrator: Any, agents: dict[str, Any], model: Any, store: Any, budget: Any = None) -> None:
        self.orchestrator = orchestrator
        self.agents = agents
        self.model = model
        self.store = store
        self.budget = budget

    @staticmethod
    def _payload(state: Any) -> dict[str, Any]:
        if isinstance(state, Mapping):
            return dict(state)
        if hasattr(state, "model_dump"):
            payload = state.model_dump(mode="python")
            if isinstance(payload, dict):
                return payload
        raise TypeError(f"Unsupported state type: {type(state).__name__}")

    @classmethod
    def _graph_state(cls, state: Any) -> GraphState:
        return state if isinstance(state, GraphState) else GraphState.model_validate(cls._payload(state))

    @classmethod
    def _worker_state(cls, state: Any) -> WorkerState:
        return state if isinstance(state, WorkerState) else WorkerState.model_validate(cls._payload(state))

    @staticmethod
    def _failure(node: str, summary: str, exc: Exception) -> dict[str, Any]:
        message = f"{type(exc).__name__}: {exc}"
        return {
            "orchestration_status": "failed",
            "orchestration_error": message,
            "events": [Event(node=node, agent=node, summary=summary, details={"error": message}, status="failed")],
        }

    @staticmethod
    def _compact_results_for_synthesis(results: list[AgentResult]) -> list[dict[str, Any]]:
        compact = []
        for r in results:
            out = dict(r.output) if isinstance(r.output, dict) else {}
            out.pop("security_checks", None)
            out.pop("observations", None)
            compact.append(
                {
                    "task_id": r.task_id,
                    "agent": r.agent,
                    "status": r.status,
                    "summary": r.summary,
                    "output": out,
                    "error": r.error,
                }
            )
        return compact

    @staticmethod
    def _build_deterministic_fallback_report(
        graph_state: GraphState,
        budget_snapshot: dict[str, Any],
        reason: str,
        classifier_missing: bool = False,
    ) -> AccentReport:
        by_agent: dict[str, dict[str, Any]] = {}
        for r in graph_state.results:
            if r.status == "completed" and isinstance(r.output, dict):
                by_agent[r.agent] = r.output

        intake = by_agent.get("media_intake", {})
        trans = by_agent.get("transcription", {})
        ling = by_agent.get("linguistic", {})
        clf = by_agent.get("accent_classifier", {})
        critic = by_agent.get("critic", {})
        rep = by_agent.get("reporting", {})

        media_source = str(graph_state.media_url or intake.get("normalized_url") or rep.get("normalized_url") or "N/A")
        detected_language = str(trans.get("detected_language") or intake.get("language_code") or rep.get("detected_language") or "unknown")
        raw_lf = str(trans.get("language_family") or intake.get("language_family") or rep.get("language_family") or "unknown").lower()
        lf = raw_lf if raw_lf in ("english", "hindi", "hinglish", "other", "unknown") else "unknown"
        is_english = bool(trans.get("is_english", lf == "english"))
        is_supported = bool(trans.get("is_supported_language", intake.get("is_supported_language", lf in ("english", "hindi", "hinglish"))))

        if classifier_missing:
            failed_msgs = [f"{r.agent} ('{r.task_id}'): {r.error}" for r in graph_state.results if r.status == "failed"]
            return AccentReport(
                title="Accent Analysis Incomplete — Acoustic Classification Did Not Run",
                media_source=media_source,
                analysis_mode=graph_state.analysis_mode,
                detected_language=detected_language,
                language_family=lf,  # type: ignore[arg-type]
                is_english_speech=is_english,
                is_supported_language=is_supported,
                detected_accent="Inconclusive (Acoustic Analysis Did Not Complete)",
                confidence_score=0.0,
                summary=(
                    "Accent classification could not be completed because an upstream agent failed before acoustic "
                    "phonetic listening ran. No accent was guessed from captions or metadata."
                ),
                explanation=reason,
                supporting_evidence=[],
                alternative_hypotheses=[],
                conflicting_evidence=failed_msgs,
                caveats=[reason, *failed_msgs],
                cost_and_runtime_summary=budget_snapshot,
            )

        detected_accent = str(
            critic.get("validated_accent")
            or rep.get("validated_accent")
            or clf.get("predicted_accent")
            or "Inconclusive"
        )
        raw_conf = critic.get("calibrated_confidence", rep.get("calibrated_confidence", clf.get("confidence_score", 0.0)))
        try:
            confidence = max(0.0, min(1.0, float(raw_conf)))
        except (TypeError, ValueError):
            confidence = 0.0

        evidence_items: list[EvidenceItem] = []
        for cue in clf.get("phonetic_cues") or []:
            if isinstance(cue, dict):
                evidence_items.append(
                    EvidenceItem(
                        modality="acoustic",
                        indicator=str(cue.get("feature", "Phonetic cue")),
                        observation=str(cue.get("observation", "")),
                        timestamp=str(cue.get("timestamp", "N/A")),
                        supports_accent=str(cue.get("indicates_accent", detected_accent)),
                    )
                )
            elif isinstance(cue, str):
                evidence_items.append(
                    EvidenceItem(
                        modality="acoustic",
                        indicator="Phonetic observation",
                        observation=cue,
                        timestamp="N/A",
                        supports_accent=detected_accent,
                    )
                )
        for ind in ling.get("indicators") or []:
            if isinstance(ind, dict):
                evidence_items.append(
                    EvidenceItem(
                        modality="linguistic",
                        indicator=str(ind.get("category", ind.get("term", "Lexical indicator"))),
                        observation=str(ind.get("context_snippet", ind.get("observation", str(ind)))),
                        timestamp=str(ind.get("timestamp", "N/A")),
                        supports_accent=str(ling.get("linguistic_accent_signal", detected_accent)),
                    )
                )

        alt_hyps: list[AccentHypothesis] = []
        for alt in (critic.get("alternative_hypotheses") or clf.get("alternative_hypotheses") or []):
            if isinstance(alt, dict):
                accent_lbl = str(alt.get("accent") or alt.get("accent_code") or "Alternative")
                try:
                    alt_conf = max(0.0, min(1.0, float(alt.get("confidence", 0.1))))
                except (TypeError, ValueError):
                    alt_conf = 0.1
                alt_hyps.append(
                    AccentHypothesis(
                        accent=accent_lbl,
                        confidence=alt_conf,
                        rationale=str(alt.get("rationale") or "Identified as a runner-up candidate during classification/critique."),
                    )
                )

        conflicts = [str(x) for x in (critic.get("conflicting_evidence") or [])]
        critique_notes = str(critic.get("critique_notes") or "")
        ling_notes = str(ling.get("grammar_and_discourse_notes") or "")
        explanation = " ".join(part for part in (critique_notes, ling_notes) if part) or (
            f"Compiled deterministically from completed specialist agents: detected {detected_language} ({detected_accent})."
        )

        return AccentReport(
            title=f"Accent Analysis: {detected_accent}",
            media_source=media_source,
            analysis_mode=graph_state.analysis_mode,
            detected_language=detected_language,
            language_family=lf,  # type: ignore[arg-type]
            is_english_speech=is_english,
            is_supported_language=is_supported,
            detected_accent=detected_accent,
            confidence_score=confidence,
            summary=f"Detected **{detected_accent}** ({int(confidence * 100)}% calibrated confidence) for {detected_language} speech.",
            explanation=explanation,
            supporting_evidence=evidence_items,
            alternative_hypotheses=alt_hyps,
            conflicting_evidence=conflicts,
            caveats=[reason],
            cost_and_runtime_summary=budget_snapshot,
        )

    def supervisor_node(self, state: Any) -> dict[str, Any]:
        graph_state = self._graph_state(state)
        history = [m.model_dump(mode="json") for m in graph_state.messages]
        try:
            plan = self.orchestrator.create_plan(graph_state, conversation_history=history)
            return {
                "plan": plan,
                "iteration": graph_state.iteration + 1,
                "orchestration_status": "planned",
                "orchestration_error": None,
                "events": [
                    Event(
                        node="supervisor",
                        agent="supervisor",
                        summary=plan.goal,
                        details={"reasoning": plan.reasoning, "tasks": [t.model_dump(mode="json") for t in plan.tasks]},
                        status="ok",
                    )
                ],
            }
        except Exception as exc:
            return self._failure("supervisor", "Supervisor DAG planning failed.", exc)

    def worker_node(self, state: Any) -> dict[str, Any]:
        worker_state = self._worker_state(state)
        task = worker_state.task
        specialist = self.agents.get(task.agent)
        if specialist is None:
            result = AgentResult(
                task_id=task.id,
                agent=task.agent,
                status="failed",
                summary="Specialist agent unavailable.",
                error=f"Unknown agent: {task.agent}",
            )
        else:
            try:
                result = specialist.run(task=task, prior_results=worker_state.prior_results)
                if not isinstance(result, AgentResult):
                    result = AgentResult.model_validate(result)
            except Exception as exc:
                result = AgentResult(
                    task_id=task.id,
                    agent=task.agent,
                    status="failed",
                    summary=f"{task.agent} agent crashed during execution.",
                    error=f"{type(exc).__name__}: {exc}",
                )
        return {
            "results": [result],
            "events": [
                Event(
                    node="worker",
                    agent=task.agent,
                    summary=result.summary,
                    details={"task": task.model_dump(mode="json"), "result": result.model_dump(mode="json")},
                    status=result.status,
                )
            ],
        }

    def join_node(self, state: Any) -> dict[str, Any]:
        graph_state = self._graph_state(state)
        if graph_state.plan is None:
            return {"orchestration_status": "failed", "orchestration_error": "Join requires an active plan."}
        completed = [r for r in graph_state.results if r.status == "completed"]
        failed = [r for r in graph_state.results if r.status == "failed"]
        all_ids = {t.id for t in graph_state.plan.tasks}
        done_ids = {r.task_id for r in graph_state.results}
        return {
            "orchestration_status": "workers_joined",
            "events": [
                Event(
                    node="join",
                    agent="orchestration",
                    summary=f"{len(completed)} completed, {len(failed)} failed, {len(all_ids - done_ids)} remaining.",
                    details={
                        "completed": [r.task_id for r in completed],
                        "failed": [r.task_id for r in failed],
                        "remaining": sorted(all_ids - done_ids),
                    },
                    status="attention" if failed else "ok",
                )
            ],
        }

    def synthesis_node(self, state: Any) -> dict[str, Any]:
        graph_state = self._graph_state(state)
        budget_snapshot = self.budget.snapshot() if self.budget is not None else {}

        if graph_state.plan is None:
            fallback = AccentReport(
                title="Workflow planning could not be completed",
                media_source=graph_state.media_url or "N/A",
                analysis_mode=graph_state.analysis_mode,
                detected_language="unknown",
                language_family="unknown",
                is_english_speech=False,
                is_supported_language=False,
                detected_accent="Inconclusive",
                confidence_score=0.0,
                summary=graph_state.orchestration_error or "Supervisor planning failed before tasks could run.",
                explanation="No specialist agents executed because planning failed.",
                caveats=[graph_state.orchestration_error or "Planning failed."],
                cost_and_runtime_summary=budget_snapshot,
            )
            return {
                "final_report": fallback,
                "orchestration_status": "failed",
                "orchestration_error": graph_state.orchestration_error or "Synthesis requires a plan.",
            }

        completed_ids = {r.task_id for r in graph_state.results if r.status == "completed"}
        incomplete = [t for t in graph_state.plan.tasks if t.id not in completed_ids]

        # ANTI-HALLUCINATION GATE: If accent_classifier was planned but never completed,
        # NEVER let synthesis LLM invent an accent from captions or metadata!
        classifier_planned = any(t.agent == "accent_classifier" for t in graph_state.plan.tasks)
        classifier_completed = any(r.agent == "accent_classifier" and r.status == "completed" for r in graph_state.results)
        if classifier_planned and not classifier_completed:
            report = self._build_deterministic_fallback_report(
                graph_state,
                budget_snapshot,
                reason="Downstream `accent_classifier` did not complete (blocked by an upstream failure), so acoustic accent classification could not be performed.",
                classifier_missing=True,
            )
        else:
            compact_results = self._compact_results_for_synthesis(graph_state.results)
            prompt = (
                "You are the final Explainable Accent Analysis Synthesis Agent.\n"
                "Use ONLY the supplied multi-agent evidence below. NEVER invent acoustic cues, quotes, timestamps, or accents.\n"
                "Rules:\n"
                f"1. Active analysis_mode is '{graph_state.analysis_mode}'.\n"
                "2. For supported English OR Hindi/Hinglish speech (under english_and_hindi), report the validated accent within the matching language family, "
                "grounded strictly in the acoustic phonetic cues and linguistic evidence returned by the agents.\n"
                "3. If the Critic/Transcription determined the language is unsupported under the active mode, set `is_supported_language=false`, "
                "`detected_accent='Not Applicable (Unsupported Language)'`, and state clearly what language was heard.\n"
                "4. Honor the Critic agent's calibrated confidence score and list conflicting evidence & alternative hypotheses.\n"
                "5. If this was a non-media request (e.g., traces or memory), answer clearly with `detected_accent='Not Applicable (Platform Query)'`.\n"
                f"Supervisor Guidance: {graph_state.plan.synthesis_guidance}\n"
                f"User Request: {graph_state.request}\n"
                f"Media Source: {graph_state.media_url or 'From user request'}\n"
                f"Compact Specialist Results: {json.dumps(compact_results, ensure_ascii=False, default=str)[:9000]}\n"
                f"Budget Telemetry: {json.dumps(budget_snapshot)}"
            )
            try:
                report = self.model.with_structured_output(AccentReport).invoke(prompt)
                if not isinstance(report, AccentReport):
                    report = AccentReport.model_validate(report)
                report.analysis_mode = graph_state.analysis_mode
            except Exception as exc:
                report = self._build_deterministic_fallback_report(
                    graph_state,
                    budget_snapshot,
                    reason=f"Final narrative synthesis used deterministic assembly after Gemini timeout ({type(exc).__name__}: {exc}); all underlying agent results are preserved.",
                    classifier_missing=False,
                )

        for task in incomplete:
            caveat = f"{task.agent} task '{task.id}' ({task.objective}) did not complete; its evidence is unavailable."
            if caveat not in report.caveats:
                report.caveats.append(caveat)

        report.cost_and_runtime_summary = self.budget.snapshot() if self.budget is not None else budget_snapshot
        status = "partial" if incomplete else "completed"
        return {
            "final_report": report,
            "orchestration_status": status,
            "events": [
                Event(
                    node="synthesis",
                    agent="synthesis",
                    summary=f"{report.detected_accent} ({int(report.confidence_score * 100)}% confidence)",
                    details={"title": report.title, "confidence_score": report.confidence_score, "language": report.detected_language},
                    status="attention" if incomplete else "ok",
                )
            ],
        }
