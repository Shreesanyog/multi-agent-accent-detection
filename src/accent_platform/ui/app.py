"""Enterprise Streamlit UI for the Multi-Agent English & Hindi Accent Detection System."""

from __future__ import annotations

import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from accent_platform.config import settings
from accent_platform.memory.store import Store
from accent_platform.security.auth import AuthService, has_permission
from accent_platform.services.workflow import Workflow
from accent_platform.ui.result_renderer import render_run_result

st.set_page_config(page_title="Multi-Agent Accent Detection Platform", layout="wide")


def _get_store() -> Store:
    cfg = settings()
    return Store(cfg.resolve_path(cfg.control_db))


def _render_auth_gate(store: Store) -> None:
    st.title("Enterprise Multi-Agent Accent Detection System")
    st.caption("LangGraph Dynamic Multi-Agent Architecture | English & Hindi Accents | Gemini 2.5 Flash | Zero System FFmpeg / Zero GPU / Zero httpx")
    auth = AuthService(store)

    tab_login, tab_reg = st.tabs(["Sign in", "Register"])
    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="admin or analyst")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", use_container_width=True)
        if submitted:
            user = auth.authenticate(username, password)
            if user is None:
                st.error("Invalid username or password. Run `python scripts/bootstrap.py` to create default accounts.")
            else:
                st.session_state.user = user
                st.session_state.thread_id = f"thread_{uuid.uuid4().hex[:8]}"
                st.session_state.last_result = None
                st.rerun()

    with tab_reg:
        with st.form("register_form"):
            new_user = st.text_input("Choose username")
            new_pass = st.text_input("Choose password (min 6 chars)", type="password")
            reg_submit = st.form_submit_button("Create Account", use_container_width=True)
        if reg_submit:
            try:
                user = auth.register(new_user, new_pass, role="user")
                st.success(f"Account '{user.username}' created with role '{user.role}'. Sign in now.")
            except Exception as exc:
                st.error(str(exc))


def _render_analyzer_page(store: Store) -> None:
    user = st.session_state.user
    cfg = settings()
    samples_dir = cfg.resolve_path(cfg.samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)
    sample_files = sorted(p.name for p in samples_dir.glob("*.wav"))
    analysis_mode = st.session_state.get("analysis_mode", cfg.default_analysis_mode)

    st.header("Accent Detection Workspace")
    st.caption(
        f"Model: `{cfg.primary_model}` | Scope: `{analysis_mode}` | Max Clip: `{cfg.max_audio_sample_seconds}s` | "
        f"Max Audio Calls/Run: `{cfg.max_audio_llm_calls_per_run}` | HTTP Transport: `stdlib urllib` (no httpx)"
    )

    col_url, col_sample = st.columns([3, 1])
    with col_url:
        media_url = st.text_input(
            "Public Video / Audio URL (YouTube, Loom, or Direct MP4/MP3/WAV)",
            placeholder="https://www.youtube.com/watch?v=...  or  https://www.loom.com/share/...",
        )
    with col_sample:
        chosen_sample = st.selectbox("Or local demo sample", ["(None)"] + sample_files)
        if chosen_sample != "(None)" and not media_url.strip():
            media_url = f"sample://{chosen_sample}"

    default_prompt = (
        "Analyze the speaker's spoken accent (English or Hindi regional accent) in this video, "
        "provide acoustic & linguistic evidence with timestamps, alternative hypotheses, and calibrated confidence."
        if analysis_mode == "english_and_hindi"
        else "Analyze the speaker's spoken English accent in this video, provide acoustic & linguistic evidence with timestamps, alternative hypotheses, and calibrated confidence."
    )
    user_prompt = st.text_area(
        "Instruction / Question for the Multi-Agent System",
        value=default_prompt,
        height=80,
    )

    if st.button("Run Dynamic Multi-Agent Analysis", type="primary"):
        if not user_prompt.strip():
            st.warning("Please enter a request.")
            return
        live_box = st.status("Running LangGraph multi-agent workflow...", expanded=True)

        def on_event(ev: dict) -> None:
            live_box.write(f"**[{ev.get('node')} / {ev.get('agent')}]** ({ev.get('status')}) — {ev.get('summary')}")

        workflow = None
        try:
            workflow = Workflow(user=user, store=store, analysis_mode=analysis_mode)
            result = workflow.run(
                request=user_prompt.strip(),
                thread_id=st.session_state.thread_id,
                media_url=media_url.strip() or None,
                on_event=on_event,
            )
            st.session_state.last_result = result
            live_box.update(label="Multi-agent analysis finished.", state="complete", expanded=False)
        except Exception as exc:
            live_box.update(label="Analysis failed.", state="error", expanded=True)
            st.error(f"{type(exc).__name__}: {exc}")
        finally:
            if workflow is not None:
                workflow.close()

    if st.session_state.get("last_result"):
        st.divider()
        render_run_result(st.session_state.last_result, store)


def _render_history_page(store: Store) -> None:
    user = st.session_state.user
    st.header("Recent Analysis Runs")
    runs = store.list_analysis_runs(user.id, limit=30)
    if not runs:
        st.info("No completed accent analysis runs yet.")
    else:
        st.dataframe(pd.DataFrame(runs), use_container_width=True, hide_index=True)


def _render_admin_page(store: Store) -> None:
    user = st.session_state.user
    if not has_permission(user, "manage_users"):
        st.error("Administrator RBAC role required.")
        return

    st.header("Administration & Governance (Admin RBAC)")
    t1, t2, t3 = st.tabs(["Users & Roles", "Governed Accent Rubric (EN + HI)", "Offline Demo Audio Samples"])

    with t1:
        users = store.list_users()
        st.dataframe(pd.DataFrame(users), use_container_width=True, hide_index=True)
        with st.form("role_form"):
            uid = st.number_input("User ID", min_value=1, step=1)
            role = st.selectbox("New Role", ["user", "analyst", "admin"])
            if st.form_submit_button("Update Role"):
                store.update_user_role(int(uid), role)
                st.success(f"Updated user {int(uid)} to role '{role}'.")
                st.rerun()

    with t2:
        rubric = store.list_accent_rubric()
        st.dataframe(pd.DataFrame(rubric), use_container_width=True, hide_index=True)
        with st.form("rubric_form"):
            lang_fam = st.selectbox("Language Family", ["english", "hindi"])
            code = st.text_input("Accent Code (snake_case)", placeholder="hi_gujarati_hindi")
            name = st.text_input("Accent Name", placeholder="Gujarati-Influenced Hindi")
            region = st.text_input("Region", placeholder="Gujarat")
            phon = st.text_area("Phonetic Cues (one per line)")
            lex = st.text_area("Lexical Cues (comma-separated)")
            conf = st.text_input("Confusable With (comma-separated)")
            if st.form_submit_button("Save Accent Category"):
                if code.strip() and name.strip():
                    store.upsert_accent_rubric(
                        accent_code=code,
                        accent_name=name,
                        region=region or "Unspecified",
                        phonetic_cues=[x.strip() for x in phon.splitlines() if x.strip()],
                        lexical_cues=[x.strip() for x in lex.split(",") if x.strip()],
                        confusable_with=[x.strip() for x in conf.split(",") if x.strip()],
                        language_family=lang_fam,
                    )
                    st.success(f"Saved rubric entry '{name}' ({lang_fam}).")
                    st.rerun()

    with t3:
        cfg = settings()
        samples_dir = cfg.resolve_path(cfg.samples_dir)
        samples_dir.mkdir(parents=True, exist_ok=True)
        uploaded = st.file_uploader("Upload local .wav sample for offline testing", type=["wav"])
        if uploaded is not None:
            safe_name = Path(uploaded.name).name
            target = samples_dir / safe_name
            target.write_bytes(uploaded.read())
            st.success(f"Saved sample as `sample://{safe_name}`.")
        existing = sorted(p.name for p in samples_dir.glob("*.wav"))
        st.write("Registered samples:", existing)


def main() -> None:
    store = _get_store()
    if "user" not in st.session_state or st.session_state.user is None:
        _render_auth_gate(store)
        return

    user = st.session_state.user
    cfg = settings()
    with st.sidebar:
        st.markdown(f"### Signed in: `{user.username}`")
        st.caption(f"Role: **{user.role.upper()}** | Thread: `{st.session_state.thread_id}`")

        mode_label = st.selectbox(
            "Language Accent Scope",
            options=["English + Hindi Accents (Default)", "Strict English-Only (Assignment Mode)"],
            index=0 if st.session_state.get("analysis_mode", cfg.default_analysis_mode) == "english_and_hindi" else 1,
        )
        st.session_state.analysis_mode = "english_and_hindi" if mode_label.startswith("English + Hindi") else "english_only"

        pages = ["Accent Analyzer", "Run History"]
        if has_permission(user, "manage_users"):
            pages.append("Administration")
        page = st.radio("Navigation", pages)

        if st.button("New Conversation Thread", use_container_width=True):
            st.session_state.thread_id = f"thread_{uuid.uuid4().hex[:8]}"
            st.session_state.last_result = None
            st.rerun()

        if st.button("Sign out", use_container_width=True):
            st.session_state.user = None
            st.session_state.last_result = None
            st.rerun()

    if page == "Accent Analyzer":
        _render_analyzer_page(store)
    elif page == "Run History":
        _render_history_page(store)
    elif page == "Administration":
        _render_admin_page(store)


if __name__ == "__main__":
    main()
