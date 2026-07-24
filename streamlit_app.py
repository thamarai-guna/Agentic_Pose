import glob
import json
import os
import subprocess
import sys

import pandas as pd
import streamlit as st

from coach.intake import ALLOWED_INJURIES, create_user_profile
from coach.recommendation import recommend_plan


def inject_theme():
    st.markdown(
        """
        <style>
        :root {
            --bg-0: #070b16;
            --bg-1: #0f1530;
            --card: rgba(17, 24, 52, 0.72);
            --border: rgba(108, 140, 255, 0.28);
            --text-main: #e9eeff;
            --text-muted: #9eb1db;
            --accent: #48e0ff;
            --good: #4be57c;
            --warn: #ffbc4a;
            --bad: #ff5c7a;
        }
        .stApp {
            background:
                radial-gradient(circle at 12% 16%, rgba(72, 224, 255, 0.22), transparent 30%),
                radial-gradient(circle at 88% 14%, rgba(157, 108, 255, 0.15), transparent 28%),
                radial-gradient(circle at 50% 92%, rgba(72, 255, 173, 0.12), transparent 35%),
                linear-gradient(180deg, var(--bg-1), var(--bg-0));
            color: var(--text-main);
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(10, 15, 35, 0.95), rgba(8, 11, 24, 0.97));
            border-right: 1px solid var(--border);
        }
        .panel {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1rem 1rem 0.8rem 1rem;
            box-shadow: 0 0 0 1px rgba(255,255,255,0.03), 0 20px 32px rgba(0,0,0,0.24);
            margin-bottom: 0.9rem;
        }
        .metric-card {
            background: rgba(9, 14, 36, 0.76);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 0.8rem 0.9rem;
        }
        .metric-label {
            color: var(--text-muted);
            font-size: 0.8rem;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }
        .metric-value {
            color: var(--text-main);
            font-size: 1.35rem;
            font-weight: 700;
            margin-top: 0.1rem;
        }
        .pill {
            display: inline-block;
            padding: 0.22rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .pill-good { background: rgba(75, 229, 124, 0.18); color: #9bffc4; border: 1px solid rgba(75, 229, 124, 0.45); }
        .pill-warn { background: rgba(255, 188, 74, 0.18); color: #ffd497; border: 1px solid rgba(255, 188, 74, 0.45); }
        .pill-bad { background: rgba(255, 92, 122, 0.18); color: #ffb3c2; border: 1px solid rgba(255, 92, 122, 0.45); }
        .pill-neutral { background: rgba(158, 177, 219, 0.14); color: #cad7f5; border: 1px solid rgba(158, 177, 219, 0.36); }
        h1, h2, h3 { color: var(--text-main) !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state():
    if "coach_pid" not in st.session_state:
        st.session_state["coach_pid"] = None
    if "selected_injury" not in st.session_state:
        st.session_state["selected_injury"] = sorted(ALLOWED_INJURIES)[0]
    if "selected_pain" not in st.session_state:
        st.session_state["selected_pain"] = 3


def load_session_files():
    return sorted(glob.glob("logs/session_*.jsonl"), key=os.path.getmtime, reverse=True)


def load_records(path):
    records = []
    if not path or not os.path.exists(path):
        return records

    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def summarize_session(path):
    records = load_records(path)
    start = next((r for r in records if r.get("event_type") == "session_start"), None)
    end = next((r for r in reversed(records) if r.get("event_type") == "session_end"), None)

    return {
        "file": os.path.basename(path),
        "session_time": start.get("timestamp") if start else None,
        "injury": start.get("payload", {}).get("injury") if start else None,
        "exercise": start.get("payload", {}).get("exercise_name") if start else None,
        "completed": end.get("payload", {}).get("completed") if end else None,
        "final_set": end.get("payload", {}).get("final_set") if end else None,
        "final_reps": end.get("payload", {}).get("final_reps") if end else None,
    }


def build_history_table(files):
    rows = [summarize_session(path) for path in files]
    if not rows:
        return pd.DataFrame(columns=["file", "session_time", "injury", "exercise", "completed", "final_set", "final_reps"])
    return pd.DataFrame(rows)


def derive_live_state(records):
    state = {
        "set": 1,
        "total_sets": None,
        "reps": 0,
        "target_reps": None,
        "phase": "unknown",
        "prediction_label": "unknown",
        "posture_score": None,
        "confidence": None,
        "safety_level": "ok",
        "safety_reason": "",
        "voice": "",
        "exercise_name": "",
        "coaching_focus": "",
    }

    for event in records:
        event_type = event.get("event_type")
        payload = event.get("payload", {})

        if event_type == "session_start":
            state["exercise_name"] = payload.get("exercise_name", state["exercise_name"])
            state["target_reps"] = payload.get("target_reps", state["target_reps"])
            state["total_sets"] = payload.get("total_sets", state["total_sets"])
        elif event_type == "agent_decision" and payload.get("decision_name") == "exercise_recommendation":
            details = payload.get("details", {})
            state["coaching_focus"] = details.get("coaching_focus", state["coaching_focus"])
        elif event_type == "telemetry":
            state["set"] = payload.get("set", state["set"])
            state["total_sets"] = payload.get("total_sets", state["total_sets"])
            state["reps"] = payload.get("reps", state["reps"])
            state["target_reps"] = payload.get("target_reps", state["target_reps"])
            state["phase"] = payload.get("phase", state["phase"])
            state["prediction_label"] = payload.get("prediction_label", state["prediction_label"])
            state["posture_score"] = payload.get("posture_score", state["posture_score"])
            state["confidence"] = payload.get("confidence", state["confidence"])
            state["safety_level"] = payload.get("safety_level", state["safety_level"])
            state["safety_reason"] = payload.get("safety_reason", state["safety_reason"])
        elif event_type == "rep_completed":
            state["set"] = payload.get("current_set", state["set"])
            state["reps"] = payload.get("reps_in_set", state["reps"])
        elif event_type == "set_changed":
            state["set"] = payload.get("new_set", state["set"])
            state["total_sets"] = payload.get("total_sets", state["total_sets"])
            state["reps"] = 0
        elif event_type == "safety_event":
            state["safety_level"] = payload.get("level", state["safety_level"])
            state["safety_reason"] = payload.get("reason", state["safety_reason"])
        elif event_type == "voice_prompt":
            state["voice"] = payload.get("text", state["voice"])

    return state


def build_trend_tables(files):
    rep_rows = []
    safety_rows = []
    score_rows = []

    for path in files:
        name = os.path.basename(path)
        records = load_records(path)

        rep_count = 0
        warn_count = 0
        pause_count = 0
        stop_count = 0
        scores = []

        for record in records:
            event_type = record.get("event_type")
            payload = record.get("payload", {})
            if event_type == "rep_completed":
                rep_count += 1
            elif event_type == "safety_event":
                level = payload.get("level")
                if level == "warn":
                    warn_count += 1
                elif level == "pause":
                    pause_count += 1
                elif level == "stop":
                    stop_count += 1
            elif event_type == "telemetry" and payload.get("posture_score") is not None:
                scores.append(float(payload.get("posture_score")))

        rep_rows.append({"session": name, "reps": rep_count})
        safety_rows.append({"session": name, "warn": warn_count, "pause": pause_count, "stop": stop_count})
        score_rows.append({"session": name, "avg_posture_score": sum(scores) / len(scores) if scores else None})

    reps_df = pd.DataFrame(rep_rows).set_index("session") if rep_rows else pd.DataFrame()
    safety_df = pd.DataFrame(safety_rows).set_index("session") if safety_rows else pd.DataFrame()
    score_df = pd.DataFrame(score_rows).set_index("session") if score_rows else pd.DataFrame()
    return reps_df, safety_df, score_df


def is_process_running(pid):
    if pid is None:
        return False
    result = subprocess.run(["tasklist", "/FI", "PID eq {}".format(pid)], capture_output=True, text=True)
    return str(pid) in result.stdout


def start_coach_process(injury, pain_level):
    env = os.environ.copy()
    env["AGENTICPOSE_INJURY"] = injury
    env["AGENTICPOSE_PAIN_LEVEL"] = str(pain_level)

    creation_flags = 0
    if os.name == "nt":
        creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP

    proc = subprocess.Popen([sys.executable, "-u", "app.py"], cwd=os.getcwd(), env=env, creationflags=creation_flags)
    return proc.pid


def stop_coach_process(pid):
    if pid is None:
        return
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True)


def render_metric_card(label, value):
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-label">{}</div>
            <div class="metric-value">{}</div>
        </div>
        """.format(label, value),
        unsafe_allow_html=True,
    )


def status_pill(level):
    if level == "ok":
        return '<span class="pill pill-good">OK</span>'
    if level in {"warn", "pause"}:
        return '<span class="pill pill-warn">{}</span>'.format(level.upper())
    if level == "stop":
        return '<span class="pill pill-bad">STOP</span>'
    return '<span class="pill pill-neutral">UNKNOWN</span>'


def short_text(text, limit=80):
    if not text:
        return ""
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def coaching_instruction(state):
    label = state.get("prediction_label", "unknown")
    phase = state.get("phase", "unknown")
    focus = state.get("coaching_focus") or "Maintain smooth motion and stable alignment."

    if label == "spine_issue":
        return "Keep chest lifted and maintain a neutral spine while in {} phase.".format(phase)
    if label == "knee_issue":
        return "Track knees in line with toes and slow down your descent in {} phase.".format(phase)
    if label == "shoulder_issue":
        return "Relax shoulders, avoid shrugging, and keep upper body steady in {} phase.".format(phase)
    return focus


def render_command_center(history_df, running, live_state):
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Command Center")
    col1, col2, col3, col4 = st.columns(4)

    total_sessions = len(history_df)
    completed_sessions = int((history_df["completed"].fillna(False) == True).sum()) if not history_df.empty else 0
    completion_rate = (completed_sessions / total_sessions * 100) if total_sessions else 0
    active_status = "Running" if running else "Idle"

    with col1:
        render_metric_card("Sessions", str(total_sessions))
    with col2:
        render_metric_card("Completed", str(completed_sessions))
    with col3:
        render_metric_card("Completion Rate", "{:.1f}%".format(completion_rate))
    with col4:
        render_metric_card("Coach Runtime", active_status)

    st.markdown("Current safety status: {}".format(status_pill(live_state.get("safety_level", "unknown"))), unsafe_allow_html=True)
    if live_state.get("safety_reason"):
        st.info(live_state.get("safety_reason"))
    st.markdown('</div>', unsafe_allow_html=True)

    if not history_df.empty:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Recent Sessions")
        st.dataframe(history_df.head(5), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)


def render_live_control(running, latest_records):
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Live Coach Control")

    live_state = derive_live_state(latest_records)

    left_col, right_col = st.columns([1.08, 0.92], gap="large")

    with left_col:
        injury = st.selectbox("Injury Profile", sorted(ALLOWED_INJURIES), index=sorted(ALLOWED_INJURIES).index(st.session_state["selected_injury"]))
        pain_level = st.slider("Pain Level", min_value=0, max_value=10, value=st.session_state["selected_pain"])
        st.session_state["selected_injury"] = injury
        st.session_state["selected_pain"] = pain_level

        profile = create_user_profile(injury, pain_level)
        plan = recommend_plan(profile)

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Start Session", use_container_width=True):
                if running:
                    st.warning("Coach is already running.")
                else:
                    st.session_state["coach_pid"] = start_coach_process(injury, pain_level)
                    st.success("Coach started with PID {}".format(st.session_state["coach_pid"]))
        with c2:
            if st.button("Emergency Stop", use_container_width=True):
                if running:
                    stop_coach_process(st.session_state["coach_pid"])
                    st.session_state["coach_pid"] = None
                    st.success("Coach process stopped")
                else:
                    st.info("Coach is not running")

        st.caption("The camera stays in the separate OpenCV runtime for stability. This page is the companion control surface.")
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.subheader("Current Plan")
        st.write("Exercise: {}".format(plan.exercise_name))
        st.write("Target: {} sets x {} reps | Rest {}s".format(plan.total_sets, plan.target_reps, plan.rest_seconds))
        st.write("Focus: {}".format(plan.coaching_focus))
        st.write("Cue: {}".format(short_text(coaching_instruction(live_state), 96)))
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.subheader("Live Telemetry")
        metric_cols = st.columns(2)
        with metric_cols[0]:
            render_metric_card("Set", "{}/{}".format(live_state.get("set"), live_state.get("total_sets") or "-"))
        with metric_cols[1]:
            render_metric_card("Reps", "{}/{}".format(live_state.get("reps"), live_state.get("target_reps") or "-"))
        metric_cols = st.columns(2)
        with metric_cols[0]:
            score = live_state.get("posture_score")
            render_metric_card("Posture Score", "{:.0f}".format(score) if isinstance(score, (int, float)) else "-")
        with metric_cols[1]:
            conf = live_state.get("confidence")
            render_metric_card("Confidence", "{:.0f}%".format(conf * 100) if isinstance(conf, (int, float)) else "-")

        st.markdown("Safety: {}".format(status_pill(live_state.get("safety_level", "unknown"))), unsafe_allow_html=True)
        st.write("Instruction: {}".format(short_text(coaching_instruction(live_state), 96)))
        if live_state.get("voice"):
            st.caption("Latest voice cue: {}".format(short_text(live_state.get("voice"), 96)))
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.subheader("Camera Companion")
        st.write("Video overlay should stay minimal: skeleton, rep count, safety color, and one short cue.")
        st.write("Long explanations, reasons, and session context stay here instead of above the camera.")
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


def render_analytics(history_df, files):
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Session Analytics")

    if history_df.empty:
        st.warning("No session data available yet.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    total_sessions = len(history_df)
    completed_sessions = int((history_df["completed"].fillna(False) == True).sum())
    completion_rate = (completed_sessions / total_sessions * 100) if total_sessions else 0
    avg_final_reps = history_df["final_reps"].dropna().astype(float).mean() if not history_df["final_reps"].dropna().empty else 0

    summary_cols = st.columns(4)
    with summary_cols[0]:
        render_metric_card("Sessions", str(total_sessions))
    with summary_cols[1]:
        render_metric_card("Completed", str(completed_sessions))
    with summary_cols[2]:
        render_metric_card("Completion Rate", "{:.1f}%".format(completion_rate))
    with summary_cols[3]:
        render_metric_card("Avg Final Reps", "{:.1f}".format(avg_final_reps))

    reps_df, safety_df, score_df = build_trend_tables(files)
    chart_left, chart_right = st.columns(2)
    with chart_left:
        if not reps_df.empty:
            st.markdown("**Rep Throughput**")
            st.line_chart(reps_df)
        if not score_df.empty:
            st.markdown("**Average Posture Score**")
            st.line_chart(score_df)
    with chart_right:
        if not safety_df.empty:
            st.markdown("**Safety Events**")
            st.bar_chart(safety_df[["warn", "pause", "stop"]])

        by_injury = history_df.groupby("injury", dropna=True).size().sort_values(ascending=False) if "injury" in history_df else pd.Series(dtype=int)
        if not by_injury.empty:
            st.markdown("**Sessions by Injury**")
            st.bar_chart(by_injury)

    st.markdown("---")
    detail_cols = st.columns([0.9, 1.1], gap="large")
    with detail_cols[0]:
        st.markdown("**Recent Sessions**")
        st.dataframe(history_df.head(8), use_container_width=True, hide_index=True)
    with detail_cols[1]:
        st.markdown("**Session Snapshot**")
        selected = st.selectbox("Pick a session", history_df["file"].tolist())
        selected_path = next((path for path in files if os.path.basename(path) == selected), None)
        selected_summary = history_df.loc[history_df["file"] == selected].iloc[0].to_dict()
        st.write("Injury: {}".format(selected_summary.get("injury") or "-"))
        st.write("Exercise: {}".format(selected_summary.get("exercise") or "-"))
        st.write("Completed: {}".format(selected_summary.get("completed") if selected_summary.get("completed") is not None else "-"))
        st.write("Final set/reps: {}/{}".format(selected_summary.get("final_set") or "-", selected_summary.get("final_reps") or "-"))

        if selected_path:
            records = load_records(selected_path)
            event_counts = {}
            for record in records:
                event_type = record.get("event_type", "unknown")
                event_counts[event_type] = event_counts.get(event_type, 0) + 1
            if event_counts:
                st.caption("Event mix")
                st.dataframe(pd.DataFrame(sorted(event_counts.items()), columns=["event_type", "count"]), use_container_width=True, hide_index=True)

    st.markdown('</div>', unsafe_allow_html=True)


def render_session_explorer(files):
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Session Explorer")
    if not files:
        st.warning("No session logs found.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    selected = st.selectbox("Session File", [os.path.basename(path) for path in files])
    selected_path = next(path for path in files if os.path.basename(path) == selected)

    records = load_records(selected_path)
    event_types = sorted(set(record.get("event_type") for record in records if record.get("event_type")))
    chosen_types = st.multiselect("Filter Event Types", event_types, default=event_types)
    filtered = [record for record in records if record.get("event_type") in chosen_types]

    timeline = [
        {
            "timestamp": record.get("timestamp"),
            "event_type": record.get("event_type"),
            "payload": record.get("payload", {}),
        }
        for record in filtered
    ]
    st.dataframe(pd.DataFrame(timeline), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="AgenticPose Control Center", layout="wide")
    inject_theme()
    init_state()

    st.title("AgenticPose AI Control Center")
    st.sidebar.header("Navigation")
    view = st.sidebar.radio(
        "Section",
        [
            "Command Center",
            "Live Coach",
            "Session Analytics",
            "Session Explorer",
        ],
    )

    if st.sidebar.button("Refresh Now", use_container_width=True):
        st.rerun()

    pid = st.session_state.get("coach_pid")
    running = is_process_running(pid)
    if not running:
        st.session_state["coach_pid"] = None

    files = load_session_files()
    history_df = build_history_table(files)
    latest_records = load_records(files[0]) if files else []

    if view == "Command Center":
        render_command_center(history_df, running, derive_live_state(latest_records))
    elif view == "Live Coach":
        render_live_control(running, latest_records)
    elif view == "Session Analytics":
        render_analytics(history_df, files)
    elif view == "Session Explorer":
        render_session_explorer(files)


if __name__ == "__main__":
    main()
