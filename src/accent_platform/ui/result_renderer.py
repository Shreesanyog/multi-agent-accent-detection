"""6-tab enterprise Streamlit result renderer for English & Hindi accent analysis."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st


def security_rows(results: list[dict[str, Any]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str, str]] = set()
    rows: list[dict[str, str]] = []
    for res in results:
        task_id = str(res.get("task_id", ""))
        agent = str(res.get("agent", "")).replace("_", " ").title()
        output = res.get("output") or {}
        checks = output.get("security_checks") if isinstance(output, dict) else None
        if isinstance(checks, list):
            for chk in checks:
                if not isinstance(chk, dict):
                    continue
                control = str(chk.get("control", ""))
                outcome = str(chk.get("outcome", ""))
                evidence = str(chk.get("evidence", ""))
                key = (task_id, control, evidence)
                if key not in seen:
                    seen.add(key)
                    rows.append(
                        {
                            "Task": task_id,
                            "Agent": agent,
                            "Control": control,
                            "Outcome": outcome,
                            "Evidence": evidence,
                        }
                    )
    return rows


def render_run_result(payload: dict[str, Any], store: Any) -> None:
    state = payload.get("state") or {}
    report = payload.get("report") or {}
    budget = payload.get("budget") or {}
    traces = payload.get("traces") or []
    results = state.get("results") or []
    plan = state.get("plan") or {}
    status = str(state.get("orchestration_status", "unknown")).title()

    completed_cnt = sum(1 for r in results if r.get("status") == "completed")
    failed_cnt = sum(1 for r in results if r.get("status") == "failed")
    planned_cnt = len(plan.get("tasks") or [])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Status", status)
    c2.metric("Detected Accent", report.get("detected_accent", "N/A"))
    c3.metric("Confidence", f"{int(float(report.get('confidence_score', 0.0)) * 100)}%")
    c4.metric("Tasks Completed", f"{completed_cnt}/{planned_cnt}", delta=f"-{failed_cnt} failed" if failed_cnt else None)
    c5.metric("Est. Gemini Cost", f"${float(budget.get('estimated_cost_usd', 0.0)):.5f}")

    tabs = st.tabs(
        [
            "Report",
            "Agent decisions",
            "Acoustic & linguistic evidence",
            "Security & cost",
            "Accent rubric (EN + HI)",
            "Diagnostics",
        ]
    )

    with tabs[0]:
        if not report:
            st.error(state.get("orchestration_error") or "No report was generated.")
        else:
            st.subheader(report.get("title", "Accent Analysis Report"))
            st.caption(
                f"Source: `{report.get('media_source', 'N/A')}`  |  "
                f"Mode: `{report.get('analysis_mode', 'english_and_hindi')}`  |  "
                f"Language: **{report.get('detected_language', 'unknown')}** (`{report.get('language_family', 'unknown')}`)  |  "
                f"Supported: **{'Yes' if report.get('is_supported_language') else 'No'}**"
            )
            st.markdown(report.get("summary", ""))
            st.markdown("#### Detailed Reasoning")
            st.markdown(report.get("explanation", ""))

            alts = report.get("alternative_hypotheses") or []
            if alts:
                st.markdown("#### Alternative Accent Hypotheses")
                st.dataframe(pd.DataFrame(alts), use_container_width=True, hide_index=True)

            conflicts = report.get("conflicting_evidence") or []
            if conflicts:
                st.markdown("#### Conflicting Evidence Identified by Critic")
                for item in conflicts:
                    st.warning(item)

            caveats = report.get("caveats") or []
            if caveats:
                st.markdown("#### Caveats & Disclosed Limitations")
                for c in caveats:
                    st.info(c)

            st.download_button(
                "Download Full JSON Report",
                data=json.dumps(report, indent=2, ensure_ascii=False),
                file_name=f"accent_report_{payload.get('run_id', 'run')}.json",
                mime="application/json",
            )

    with tabs[1]:
        st.subheader("Supervisor Dynamic Plan")
        if plan:
            st.markdown(f"**Goal:** {plan.get('goal', '')}")
            st.markdown(f"**Planning Rationale:** {plan.get('reasoning', '')}")
            st.dataframe(pd.DataFrame(plan.get("tasks") or []), use_container_width=True, hide_index=True)
        st.subheader("Dynamic Specialist Tool Decisions")
        for res in results:
            badge = "COMPLETED" if res.get("status") == "completed" else "FAILED"
            with st.expander(f"[{badge}] {res.get('task_id')} ({res.get('agent')}) — {res.get('summary')}", expanded=False):
                if res.get("error"):
                    st.error(res["error"])
                if res.get("tool_calls"):
                    st.markdown("**Tool Call Audit Trail (Chosen Dynamically by Agent):**")
                    st.dataframe(pd.DataFrame(res["tool_calls"]), use_container_width=True, hide_index=True)
                st.markdown("**Structured Agent Output:**")
                st.json(res.get("output") or {})

    with tabs[2]:
        evidence_items = report.get("supporting_evidence") or []
        st.subheader("Cited Acoustic & Linguistic Evidence")
        if evidence_items:
            st.dataframe(pd.DataFrame(evidence_items), use_container_width=True, hide_index=True)
        else:
            st.info("No structured supporting evidence items were cited.")

        for res in results:
            if res.get("agent") == "transcription":
                st.subheader("Speech-to-Text Transcript & Timestamps")
                out = res.get("output") or {}
                if out.get("transcript"):
                    st.text_area("Transcript", out["transcript"], height=140, disabled=True)
                if out.get("segments"):
                    st.dataframe(pd.DataFrame(out["segments"]), use_container_width=True, hide_index=True)
            elif res.get("agent") == "accent_classifier":
                out = res.get("output") or {}
                if out.get("acoustic_dsp"):
                    st.subheader("CPU Acoustic DSP Signal Metrics (Zero GPU / $0)")
                    st.json(out["acoustic_dsp"])

    with tabs[3]:
        st.subheader("Observed Media, SSRF & Audit Security Controls")
        sec_rows = security_rows(results)
        if sec_rows:
            st.dataframe(pd.DataFrame(sec_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No media or audit security events recorded for this run.")

        st.subheader("Gemini 2.5 Flash Quota & Cost Telemetry")
        if budget:
            st.json(budget)

    with tabs[4]:
        st.subheader("Governed Enterprise Accent Rubric — English & Hindi (control.db)")
        rubric = store.list_accent_rubric()
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Language": r["language_family"].upper(),
                        "Code": r["accent_code"],
                        "Accent": r["accent_name"],
                        "Region": r["region"],
                        "Phonetic Cues": " | ".join(r["phonetic_cues"][:2]),
                        "Lexical Cues": ", ".join(r["lexical_cues"][:6]),
                        "Confusable With": ", ".join(r["confusable_with"]),
                    }
                    for r in rubric
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tabs[5]:
        st.subheader("OpenTelemetry Execution Span Waterfall")
        if traces:
            df = pd.DataFrame(traces)
            t0 = int(df["start_time_ns"].min())
            df["offset_ms"] = (df["start_time_ns"] - t0) / 1_000_000.0
            fig = px.bar(
                df,
                x="duration_ms",
                y="name",
                base="offset_ms",
                color="outcome",
                orientation="h",
                color_discrete_map={"ok": "#0f766e", "error": "#dc2626", "failed": "#dc2626", "partial": "#d97706", "blocked": "#6b7280"},
                labels={"duration_ms": "Duration (ms)", "name": "Span", "outcome": "Outcome"},
                title="LangGraph Node, Agent & Tool Timing (Metadata Only)",
            )
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df[["name", "outcome", "duration_ms", "created_at"]], use_container_width=True, hide_index=True)
        else:
            st.info("No OpenTelemetry spans recorded for this run.")
