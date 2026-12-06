"""Tests for strict Pydantic contracts, custom state reducers, DAG validation, zero httpx, and dynamic agent loop."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from accent_platform.agents.base import SpecialistAgent
from accent_platform.contracts import (
    AccentReport,
    AgentResult,
    ChatMessage,
    Event,
    SupervisorPlan,
    TaskSpec,
    ToolChoice,
)
from accent_platform.mcp.clients import Clients
from accent_platform.memory.store import Store
from accent_platform.orchestration.orchestrator import SupervisorOrchestrator
from accent_platform.orchestration.state import merge_agent_results, merge_events, merge_messages
from accent_platform.services.budget import RunBudget
from accent_platform.tools.runtime import MediaRuntime


class _FakeStructuredRunner:
    def __init__(self, responses):
        self._responses = list(responses)

    def invoke(self, prompt, **kwargs):
        return self._responses.pop(0)


class _FakeModel:
    def __init__(self, responses):
        self._runner = _FakeStructuredRunner(responses)

    def with_structured_output(self, schema, **kwargs):
        return self._runner


class TestCoreArchitecture(unittest.TestCase):
    def test_zero_httpx_imports_in_src(self):
        src_root = Path(__file__).resolve().parents[1] / "src"
        for py_file in src_root.rglob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            self.assertNotIn("import httpx", text, f"Found forbidden httpx import in {py_file}")
            self.assertNotIn("from httpx", text, f"Found forbidden httpx import in {py_file}")

    def test_strict_contracts_forbid_hallucinated_fields(self):
        with self.assertRaises(ValidationError):
            TaskSpec(id="t1", agent="media_intake", objective="Validate URL", bogus_field=123)  # type: ignore[call-arg]

        with self.assertRaises(ValidationError):
            AccentReport(
                title="Test",
                detected_accent="Bihari / Eastern UP Hindi",
                confidence_score=1.5,
                summary="Summary",
                explanation="Explanation",
            )

    def test_custom_reducers_merge_and_deduplicate(self):
        m1 = [ChatMessage(role="user", content="hello", created_at="2026-01-01T00:00:00Z")]
        m2 = [
            {"role": "user", "content": "hello", "created_at": "2026-01-01T00:00:01Z"},
            {"role": "assistant", "content": "hi", "created_at": "2026-01-01T00:00:02Z"},
        ]
        self.assertEqual(len(merge_messages(m1, m2)), 2)

        r1 = [AgentResult(task_id="t1", agent="media_intake", status="completed", summary="v1")]
        r2 = [
            AgentResult(task_id="t1", agent="media_intake", status="completed", summary="v2"),
            AgentResult(task_id="t2", agent="transcription", status="completed", summary="done"),
        ]
        merged_res = merge_agent_results(r1, r2)
        self.assertEqual([r.task_id for r in merged_res], ["t1", "t2"])
        self.assertEqual(merged_res[0].summary, "v2")

        ev = Event(node="worker", agent="critic", summary="ok", timestamp="2026-01-01T00:00:00Z")
        self.assertEqual(len(merge_events([ev], [ev.model_dump(mode="json")])), 1)

    def test_supervisor_dag_validation_blocks_cycles_and_unknown_deps(self):
        valid_plan = SupervisorPlan(
            goal="Analyze Hindi regional accent",
            reasoning="Wave 1 intake -> Wave 2 STT -> Wave 3 parallel linguistic+classifier -> Wave 4 critic",
            tasks=[
                TaskSpec(id="t1", agent="media_intake", objective="Validate and extract audio"),
                TaskSpec(id="t2", agent="transcription", objective="Transcribe speech", depends_on=["t1"]),
                TaskSpec(id="t3", agent="linguistic", objective="Analyze lexicon", depends_on=["t2"]),
                TaskSpec(id="t4", agent="accent_classifier", objective="Classify accent", depends_on=["t1", "t2"]),
                TaskSpec(id="t5", agent="critic", objective="Audit evidence", depends_on=["t2", "t3", "t4"]),
            ],
        )
        self.assertEqual(len(SupervisorOrchestrator._validate(valid_plan).tasks), 5)

        cyclic_plan = SupervisorPlan(
            goal="Bad cyclic plan",
            reasoning="Cycle test",
            tasks=[
                TaskSpec(id="task_a", agent="media_intake", objective="Step A", depends_on=["task_b"]),
                TaskSpec(id="task_b", agent="transcription", objective="Step B", depends_on=["task_a"]),
            ],
        )
        with self.assertRaisesRegex(ValueError, "Circular dependency"):
            SupervisorOrchestrator._validate(cyclic_plan)

        missing_dep = SupervisorPlan(
            goal="Missing dep",
            reasoning="Unknown dep test",
            tasks=[TaskSpec(id="task_a", agent="transcription", objective="Step A", depends_on=["ghost"])],
        )
        with self.assertRaisesRegex(ValueError, "unknown task ID"):
            SupervisorOrchestrator._validate(missing_dep)

    def test_dynamic_specialist_agent_enforces_sandbox_and_executes_hindi_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "control.db")
            budget = RunBudget()
            runtime = MediaRuntime(
                run_id="test_run",
                cache_dir=Path(tmp) / "cache",
                samples_dir=Path(tmp) / "samples",
                gemini_api_key="",
                analysis_mode="english_and_hindi",
                budget=budget,
            )
            clients = Clients(runtime=runtime, store=store, user_id=1)

            class _TestLingAgent(SpecialistAgent):
                name = "linguistic"
                mission = "Test dynamic tool choice"
                allowed_tools = ["analyze_lexical_markers", "search_accent_lexicon"]

            fake_model = _FakeModel(
                [
                    ToolChoice(thought="Try unauthorized tool", complete=False, tool_name="write_memory", arguments={"key": "k", "value": "v"}),
                    ToolChoice(
                        thought="Scan Hindi transcript for regional lexical markers",
                        complete=False,
                        tool_name="analyze_lexical_markers",
                        arguments={"transcript": "अरे बाबू काहे परेशान हो, हमरा काम एकदम ठीक बा।", "language_family": "hindi"},
                    ),
                    ToolChoice(
                        thought="Done",
                        complete=True,
                        summary="Found Bihari / Eastern UP Hindi lexical markers",
                        final_output={"linguistic_accent_signal": "Bihari / Eastern UP Hindi (Bhojpuri-Awadhi Influenced)"},
                    ),
                ]
            )
            agent = _TestLingAgent(model=fake_model, clients=clients, max_calls=5)
            result = agent.run(
                task=TaskSpec(id="t_ling", agent="linguistic", objective="Analyze Hindi regional phrases"),
                prior_results=[],
            )
            self.assertEqual(result.status, "completed")
            self.assertEqual(result.tool_calls[0]["status"], "blocked")
            self.assertEqual(result.tool_calls[1]["status"], "completed")
            self.assertIn("Bihari", result.output["linguistic_accent_signal"])


    def test_traced_model_retries_on_504_deadline_exceeded(self):
        from accent_platform.services.tracing import TracedModel

        class _Flaky504Runner:
            def __init__(self):
                self.calls = 0

            def invoke(self, prompt, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("504 DEADLINE_EXCEEDED: Deadline expired before operation could complete.")
                return ToolChoice(thought="Recovered", complete=True, summary="ok")

        class _FlakyModel:
            def __init__(self):
                self.runner = _Flaky504Runner()

            def with_structured_output(self, schema, **kwargs):
                return self.runner

        flaky = _FlakyModel()
        traced = TracedModel(flaky, tracing=None, budget=RunBudget(), max_attempts=3, backoff_base_seconds=0.01)
        out = traced.with_structured_output(ToolChoice).invoke("test prompt")
        self.assertTrue(out.complete)
        self.assertEqual(flaky.runner.calls, 2)

    def test_accent_classifier_blocks_completion_without_audio_listening(self):
        from accent_platform.agents.accent_classifier import Agent as ClassifierAgent

        class _LazyThenGood:
            def __init__(self):
                self.n = 0

            def with_structured_output(self, schema, **kwargs):
                return self

            def invoke(self, prompt, **kwargs):
                self.n += 1
                if self.n == 1:
                    return ToolChoice(thought="Guess US", complete=True, summary="US", final_output={"predicted_accent": "General American (US)"})
                if self.n == 2:
                    return ToolChoice(thought="Listen to WAV", complete=False, tool_name="analyze_audio_phonetics_gemini", arguments={"clip_id": "clip_abc1234567"})
                if self.n == 3:
                    return ToolChoice(thought="DSP", complete=False, tool_name="extract_acoustic_features", arguments={"clip_id": "clip_abc1234567"})
                return ToolChoice(thought="Done", complete=True, summary="Australian English", final_output={"predicted_accent": "Australian English", "confidence_score": 0.84})

        class _MockClients:
            def call(self, name, args):
                if name == "analyze_audio_phonetics_gemini":
                    return {"primary_acoustic_accent": "Australian English", "phonetic_cues": [{"feature": "Non-rhoticity", "observation": "power -> pow-uh", "timestamp": "00:02", "indicates_accent": "Australian English"}]}
                if name == "extract_acoustic_features":
                    return {"duration_seconds": 11.06, "snr_proxy_db": 40.2}
                raise ValueError(name)

        agent = ClassifierAgent(model=_LazyThenGood(), clients=_MockClients(), max_calls=6)
        prior = [
            AgentResult(task_id="t1", agent="media_intake", status="completed", summary="ok", output={"clip_id": "clip_abc1234567"}),
            AgentResult(task_id="t2", agent="transcription", status="completed", summary="ok", output={"is_supported_language": True, "language_family": "english"}),
        ]
        res = agent.run(TaskSpec(id="t4", agent="accent_classifier", objective="Classify"), prior)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.tool_calls[0]["status"], "blocked")
        self.assertTrue(res.output["phonetics_verified"])
        self.assertEqual(res.output["predicted_accent"], "Australian English")

    def test_synthesis_blocks_hallucination_when_classifier_failed_or_blocked(self):
        from accent_platform.orchestration.nodes import GraphNodes
        from accent_platform.orchestration.state import GraphState

        class _NeverCallModel:
            def with_structured_output(self, schema, **kwargs):
                raise AssertionError("Synthesis LLM must not be called to guess an accent when accent_classifier never ran!")

        nodes = GraphNodes(orchestrator=None, agents={}, model=_NeverCallModel(), store=None, budget=RunBudget())
        gs = GraphState(
            run_id="r_block",
            user_id=1,
            thread_id="th1",
            request="Analyze accent",
            media_url="https://www.youtube.com/shorts/rVbRKkm4kQ0",
            plan=SupervisorPlan(
                goal="Analyze accent",
                reasoning="Multi-wave plan",
                tasks=[
                    TaskSpec(id="t1", agent="media_intake", objective="Extract clip"),
                    TaskSpec(id="t2", agent="transcription", objective="Transcribe", depends_on=["t1"]),
                    TaskSpec(id="t3", agent="accent_classifier", objective="Classify", depends_on=["t1", "t2"]),
                ],
            ),
            results=[
                AgentResult(task_id="t1", agent="media_intake", status="completed", summary="ok", output={"normalized_url": "https://www.youtube.com/shorts/rVbRKkm4kQ0", "language_code": "en", "language_family": "english"}),
                AgentResult(task_id="t2", agent="transcription", status="failed", summary="failed", error="504 DEADLINE_EXCEEDED"),
            ],
        )
        out = nodes.synthesis_node(gs)
        self.assertEqual(out["orchestration_status"], "partial")
        self.assertEqual(out["final_report"].confidence_score, 0.0)
        self.assertIn("Inconclusive", out["final_report"].detected_accent)


if __name__ == "__main__":
    unittest.main()
