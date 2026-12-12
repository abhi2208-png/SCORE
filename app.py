from html import escape
import re
import time

import streamlit as st

from agents import (
    agent_messages_to_text,
    build_reader_agent,
    build_search_agent,
    build_critic_chain,
    build_writer_chain,
    message_content_to_text,
)


st.set_page_config(
    page_title="SCoRe · Research workspace",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --paper: #f7f7f3;
        --surface: #ffffff;
        --ink: #17231f;
        --muted: #78827d;
        --line: #e6e9e3;
        --green: #1d765d;
        --green-soft: #e9f4ef;
        --lime: #d7ed9b;
        --amber: #bc7831;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }
    .stApp {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(215,237,155,.20), transparent 28rem),
            var(--paper);
    }
    #MainMenu, footer { visibility: hidden; }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 1280px;
        padding: 2rem 3.2rem 4rem;
    }
    [data-testid="stSidebar"] {
        background: #f0f2ec;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] .block-container {
        padding: 1.7rem 1.3rem;
    }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: .75rem;
        margin: .2rem 0 2.2rem;
    }
    .brand-mark {
        width: 40px;
        height: 40px;
        display: grid;
        place-items: center;
        border-radius: 13px;
        color: #fff;
        background: var(--green);
        font: 800 1rem 'Manrope', sans-serif;
        letter-spacing: -.08em;
        box-shadow: 0 5px 14px rgba(29,118,93,.18);
    }
    .brand-name {
        font: 800 1rem 'Manrope', sans-serif;
        letter-spacing: -.04em;
        color: var(--ink);
    }
    .brand-caption {
        margin-top: 2px;
        color: var(--muted);
        font-size: .68rem;
    }
    .side-label, .eyebrow, .stage-index, .meta-label {
        color: var(--muted);
        font: 500 .65rem 'DM Mono', monospace;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .side-label { margin: 0 0 .7rem; }
    .side-copy {
        color: #55615b;
        font-size: .83rem;
        line-height: 1.65;
    }
    .side-stack {
        margin: 1rem 0 1.7rem;
        padding: .9rem 1rem;
        background: rgba(255,255,255,.62);
        border: 1px solid var(--line);
        border-radius: 12px;
    }
    .stack-row {
        display: flex;
        justify-content: space-between;
        gap: .5rem;
        padding: .38rem 0;
        color: #48534e;
        font-size: .76rem;
    }
    .stack-row + .stack-row { border-top: 1px solid #edf0ea; }
    .stack-row span:last-child {
        color: var(--green);
        font: 500 .68rem 'DM Mono', monospace;
    }
    .sidebar-foot {
        margin-top: 2.5rem;
        color: #919b94;
        font: .64rem 'DM Mono', monospace;
        line-height: 1.7;
    }

    .topline {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 1.1rem;
        border-bottom: 1px solid var(--line);
        color: var(--muted);
        font-size: .76rem;
    }
    .topline-tag {
        color: var(--green);
        font: 500 .66rem 'DM Mono', monospace;
        letter-spacing: .1em;
        text-transform: uppercase;
    }
    .hero {
        display: grid;
        grid-template-columns: minmax(0, 1fr) 230px;
        gap: 2rem;
        align-items: end;
        padding: 3.25rem 0 2.5rem;
    }
    .eyebrow { color: var(--green); margin-bottom: .85rem; }
    .hero h1 {
        margin: 0;
        color: var(--ink);
        font: 800 clamp(2.8rem, 6vw, 5rem)/.98 'Manrope', sans-serif;
        letter-spacing: -.075em;
    }
    .hero h1 span { color: var(--green); }
    .hero-copy {
        max-width: 680px;
        margin: 1.1rem 0 0;
        color: #68736d;
        font-size: 1rem;
        line-height: 1.75;
    }
    .hero-note {
        padding: 1.1rem 1.2rem;
        background: rgba(255,255,255,.62);
        border: 1px solid var(--line);
        border-radius: 15px;
    }
    .hero-note strong {
        display: block;
        margin: .35rem 0;
        font: 700 1.2rem 'Manrope', sans-serif;
        letter-spacing: -.04em;
    }
    .hero-note p {
        margin: 0;
        color: var(--muted);
        font-size: .75rem;
        line-height: 1.5;
    }

    .section-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 1rem;
        margin: 1.7rem 0 .85rem;
    }
    .section-head h2 {
        margin: 0;
        color: var(--ink);
        font: 700 1.2rem 'Manrope', sans-serif;
        letter-spacing: -.04em;
    }
    .section-caption { color: var(--muted); font-size: .76rem; }
    .input-panel {
        padding: 1.4rem 1.5rem 1.1rem;
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 17px;
        box-shadow: 0 8px 26px rgba(30,48,38,.035);
    }
    .stTextInput label {
        color: #394840 !important;
        font-size: .8rem !important;
        font-weight: 600 !important;
    }
    .stTextInput input {
        min-height: 3.15rem;
        border: 1px solid #dfe5de !important;
        border-radius: 10px !important;
        background: #fbfcfa !important;
        color: var(--ink) !important;
        font-size: .92rem !important;
    }
    .stTextInput input:focus {
        border-color: var(--green) !important;
        box-shadow: 0 0 0 3px rgba(29,118,93,.1) !important;
    }
    .stTextInput input::placeholder { color: #a2aaa4 !important; }
    .stButton > button {
        min-height: 2.7rem;
        border: 1px solid #dfe5de;
        border-radius: 9px;
        background: #fff;
        color: #526058;
        font-size: .78rem;
        font-weight: 600;
        transition: .15s ease;
    }
    .stButton > button:hover {
        border-color: #a8c9b9;
        color: var(--green);
        background: #f7fbf8;
    }
    .primary-action .stButton > button {
        min-height: 3.1rem;
        border: 0;
        background: var(--green);
        color: white;
        font: 700 .88rem 'Manrope', sans-serif;
        box-shadow: 0 6px 16px rgba(29,118,93,.16);
    }
    .primary-action .stButton > button:hover {
        background: #155f4a;
        color: white;
        border: 0;
        transform: translateY(-1px);
    }
    .suggestion-label {
        margin: .75rem 0 .35rem;
        color: #89938c;
        font: 500 .62rem 'DM Mono', monospace;
        letter-spacing: .1em;
        text-transform: uppercase;
    }

    .pipeline-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: .75rem;
    }
    .stage-card {
        min-height: 119px;
        position: relative;
        padding: 1rem 1.05rem;
        background: rgba(255,255,255,.72);
        border: 1px solid var(--line);
        border-radius: 13px;
        transition: border-color .2s, background .2s;
    }
    .stage-card.active {
        background: #f1f8f4;
        border-color: #9dcab4;
    }
    .stage-card.done {
        background: #f3f8f1;
        border-color: #c4d9b7;
    }
    .stage-card.failed {
        background: #fbf3f2;
        border-color: #e4b6b0;
    }
    .stage-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .stage-index { color: #9ba59e; font-size: .62rem; }
    .stage-status {
        color: #a0a9a2;
        font: 500 .59rem 'DM Mono', monospace;
        letter-spacing: .06em;
    }
    .stage-card.active .stage-status { color: var(--amber); }
    .stage-card.done .stage-status { color: var(--green); }
    .stage-card.failed .stage-status { color: #b94a48; }
    .stage-card h3 {
        margin: .8rem 0 .25rem;
        color: var(--ink);
        font: 700 .88rem 'Manrope', sans-serif;
        letter-spacing: -.02em;
    }
    .stage-card p {
        margin: 0;
        color: var(--muted);
        font-size: .7rem;
        line-height: 1.45;
    }
    .pipeline-overview {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: .85rem;
        color: #647169;
        font-size: .75rem;
    }
    .pipeline-overview strong {
        color: var(--ink);
        font: 700 .82rem 'Manrope', sans-serif;
    }
    .pipeline-count {
        color: var(--green);
        font: 500 .65rem 'DM Mono', monospace;
        letter-spacing: .08em;
        text-transform: uppercase;
    }
    .stage-detail {
        margin-top: .55rem;
        color: #9aa39d;
        font: .61rem 'DM Mono', monospace;
    }
    [data-testid="stProgressBarTrack"] {
        background: #e6e9e3 !important;
    }
    [data-testid="stProgressBarTrack"] > div {
        background: var(--green) !important;
    }

    .result-shell {
        margin-top: 1.2rem;
        padding: 1.5rem 1.65rem;
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 16px;
        box-shadow: 0 8px 26px rgba(30,48,38,.035);
    }
    .result-title {
        margin: 0 0 .35rem;
        color: var(--ink);
        font: 700 1.15rem 'Manrope', sans-serif;
        letter-spacing: -.04em;
    }
    .result-subtitle { color: var(--muted); font-size: .76rem; }
    .result-divider { height: 1px; margin: 1rem 0; background: var(--line); }
    .report-content {
        color: #35413a;
        font-size: .91rem;
        line-height: 1.8;
    }
    .report-content h1, .report-content h2, .report-content h3 {
        color: var(--ink);
        font-family: 'Manrope', sans-serif;
        letter-spacing: -.03em;
    }
    .review-score {
        display: flex;
        align-items: center;
        gap: 1rem;
        margin: .4rem 0 1.2rem;
        padding: 1rem 1.15rem;
        border: 1px solid #d5e7db;
        border-radius: 13px;
        background: #f3f8f4;
    }
    .review-score-number {
        color: var(--green);
        font: 800 2.1rem/1 'Manrope', sans-serif;
        letter-spacing: -.07em;
        white-space: nowrap;
    }
    .review-score-copy { color: #647169; font-size: .78rem; line-height: 1.55; }
    .review-score-copy strong { color: var(--ink); }
    .review-dimension-title {
        color: #526158;
        font: 600 .68rem 'DM Mono', monospace;
        letter-spacing: .04em;
        text-transform: uppercase;
    }
    .review-rationale { color: #68746d; font-size: .77rem; line-height: 1.6; }
    .review-verdict {
        margin-top: .8rem;
        padding: .9rem 1rem;
        border-left: 3px solid var(--green);
        border-radius: 0 10px 10px 0;
        background: #f3f8f4;
        color: #394840;
        font-size: .86rem;
        line-height: 1.6;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 11px;
        background: rgba(255,255,255,.65);
    }
    [data-testid="stExpander"] summary {
        color: #536159;
        font-size: .8rem;
        font-weight: 600;
    }
    .footer {
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid var(--line);
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        color: #929b94;
        font: .62rem 'DM Mono', monospace;
        letter-spacing: .04em;
    }
    @media (max-width: 900px) {
        .block-container { padding: 1.4rem 1.2rem 3rem; }
        .hero { grid-template-columns: 1fr; padding: 2.3rem 0 1.7rem; }
        .hero-note { display: none; }
        .pipeline-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 520px) {
        .pipeline-grid { grid-template-columns: 1fr; }
        .footer { flex-direction: column; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


STAGES = [
    ("search", "Search Agent", "Discovers recent sources and useful evidence."),
    ("reader", "Reader Agent", "Extracts deeper context from a relevant source."),
    ("writer", "Research Writer", "Synthesizes findings into a structured report."),
    ("critic", "Critic Review", "Scores the report against a transparent rubric."),
]


def render_pipeline(active_stage=None, completed=None, durations=None, failed_stage=None):
    completed = completed or set()
    durations = durations or {}
    if failed_stage:
        summary = f"Run stopped during {dict((key, title) for key, title, _ in STAGES)[failed_stage]}"
    elif active_stage:
        summary = f"Stage {next(i for i, item in enumerate(STAGES, start=1) if item[0] == active_stage)} of 4 · processing"
    elif len(completed) == len(STAGES):
        summary = "All stages complete · report ready"
    elif completed:
        summary = f"{len(completed)} of 4 stages complete · ready to resume"
    else:
        summary = "Four coordinated stages · evidence through review"

    cards = []
    for index, (key, title, description) in enumerate(STAGES, start=1):
        state = (
            "done" if key in completed
            else "failed" if key == failed_stage
            else "active" if key == active_stage
            else ""
        )
        status = {
            "done": "COMPLETE",
            "failed": "FAILED",
            "active": "IN PROGRESS",
            "": "QUEUED",
        }[state]
        if state == "done":
            detail = f"Completed in {durations[key]:.1f}s" if key in durations else "Stage complete"
        elif state == "failed":
            detail = "Stopped · check the run message below"
        elif state == "active":
            detail = "Working now"
        else:
            detail = "Waiting for previous stage" if index > len(completed) + 1 else "Ready"
        cards.append(
            f"""<div class="stage-card {state}">
                <div class="stage-top">
                    <span class="stage-index">STAGE {index:02d}</span>
                    <span class="stage-status">{status}</span>
                </div>
                <h3>{title}</h3>
                <p>{description}</p>
                <div class="stage-detail">{detail}</div>
            </div>""".strip()
        )
    return (
        f'<div class="pipeline-overview"><strong>{summary}</strong>'
        f'<span class="pipeline-count">{len(completed)} / 4 complete</span></div>'
        '<div class="pipeline-grid">'
        + "\n".join(cards)
        + "</div>"
    )


def select_topic(topic):
    st.session_state["topic_input"] = topic


def critic_review_to_text(review):
    if isinstance(review, str):
        return review
    if hasattr(review, "overall_score"):
        strengths = "\n".join(f"- {item}" for item in review.strengths)
        improvements = "\n".join(f"- {item}" for item in review.improvements)
        return (
            f"Score: {review.overall_score}/10\n\n"
            f"Score rationale:\n{review.score_rationale}\n\n"
            f"Strengths:\n{strengths}\n\n"
            f"Areas to Improve:\n{improvements}\n\n"
            f"One line verdict:\n{review.verdict}"
        )
    return str(review)


def start_new_research():
    st.session_state["results"] = {}
    st.session_state["pipeline_state"] = set()
    st.session_state["stage_durations"] = {}
    st.session_state["research_topic"] = ""
    st.session_state["topic_input"] = ""


if "results" not in st.session_state:
    st.session_state["results"] = {}
if "pipeline_state" not in st.session_state:
    st.session_state["pipeline_state"] = set()
if "stage_durations" not in st.session_state:
    st.session_state["stage_durations"] = {}
if "research_topic" not in st.session_state:
    st.session_state["research_topic"] = ""


with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">SC</div>
            <div>
                <div class="brand-name">SCoRe</div>
                <div class="brand-caption">Research workspace</div>
            </div>
        </div>
        <div class="side-label">About the project</div>
        <div class="side-copy">
            A Search–Critique–Orchestrated framework for autonomous research
            report generation, built with LangChain LCEL.
        </div>
        <div class="side-label" style="margin-top:1.8rem">System architecture</div>
        <div class="side-stack">
            <div class="stack-row"><span>Orchestration</span><span>LCEL</span></div>
            <div class="stack-row"><span>Web discovery</span><span>TAVILY</span></div>
            <div class="stack-row"><span>Language model</span><span>GEMINI</span></div>
            <div class="stack-row"><span>Review loop</span><span>CRITIC</span></div>
        </div>
        <div class="side-label">Workflow</div>
        <div class="side-copy">
            Discover sources → read for context → write a report → review the draft.
        </div>
        <div class="sidebar-foot">AUTONOMOUS RESEARCH SYSTEM<br>VERSION 1.0 · STREAMLIT</div>
        """,
        unsafe_allow_html=True,
    )
    st.button("＋  New research", on_click=start_new_research, use_container_width=True)


st.markdown(
    """
    <div class="topline">
        <span>Independent research, thoughtfully orchestrated</span>
        <span class="topline-tag">Multi-agent research system</span>
    </div>
    <section class="hero">
        <div>
            <div class="eyebrow">Search · Critique · Orchestrate</div>
            <h1>SCo<span>Re</span></h1>
            <p class="hero-copy">
                A framework for autonomous research report generation.
                Turn a question into a sourced, structured report through a
                transparent four-stage workflow.
            </p>
        </div>
        <div class="hero-note">
            <div class="meta-label">The method</div>
            <strong>Evidence to insight.</strong>
            <p>Specialized agents work in sequence, with a final critic review.</p>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="section-head">
        <h2>Start a research run</h2>
        <span class="section-caption">Choose a focused topic or research question</span>
    </div>
    <div class="input-panel">
    """,
    unsafe_allow_html=True,
)
topic = st.text_input(
    "Research topic",
    placeholder="e.g. How are solid-state batteries changing electric vehicles?",
    key="topic_input",
    label_visibility="visible",
)

suggestion_label, suggestion_a, suggestion_b, suggestion_c = st.columns([1.1, 2, 2, 2])
with suggestion_label:
    st.markdown('<div class="suggestion-label">Try a topic</div>', unsafe_allow_html=True)
with suggestion_a:
    st.button(
        "AI agents in scientific research",
        on_click=select_topic,
        args=("AI agents in scientific research",),
        use_container_width=True,
    )
with suggestion_b:
    st.button(
        "CRISPR gene-editing advances",
        on_click=select_topic,
        args=("CRISPR gene-editing advances",),
        use_container_width=True,
    )
with suggestion_c:
    st.button(
        "Progress in fusion energy",
        on_click=select_topic,
        args=("Progress in fusion energy",),
        use_container_width=True,
    )

action_col, helper_col = st.columns([1.2, 4])
with action_col:
    st.markdown('<div class="primary-action">', unsafe_allow_html=True)
    run_btn = st.button("Run research  →", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
with helper_col:
    st.markdown(
        '<div style="padding:.8rem 0;color:#7e8981;font-size:.75rem">'
        "The system searches the web, reads a relevant source, drafts a report, "
        "then returns a critic review."
        "</div>",
        unsafe_allow_html=True,
    )
st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="section-head">
        <h2>Research pipeline</h2>
        <span class="section-caption">Four stages · one evidence-led report</span>
    </div>
    """,
    unsafe_allow_html=True,
)
pipeline_placeholder = st.empty()
progress_placeholder = st.empty()
pipeline_placeholder.markdown(
    render_pipeline(
        completed=st.session_state["pipeline_state"],
        durations=st.session_state["stage_durations"],
    ),
    unsafe_allow_html=True,
)
initial_progress = round(
    100 * len(st.session_state["pipeline_state"]) / len(STAGES)
)
progress_placeholder.progress(
    initial_progress,
    text="All stages complete" if initial_progress == 100 else "Ready to begin · four coordinated stages",
)

if run_btn:
    if not topic.strip():
        st.warning("Enter a research topic to start the pipeline.")
    else:
        topic_value = topic.strip()
        st.session_state["research_topic"] = topic_value
        st.session_state["results"] = {}
        st.session_state["pipeline_state"] = set()
        st.session_state["stage_durations"] = {}
        results = st.session_state["results"]
        completed = st.session_state["pipeline_state"]
        durations = st.session_state["stage_durations"]
        run_context = {"active_stage": None, "started_at": None}

        def update_pipeline(active_stage=None, failed_stage=None, message=None):
            pipeline_placeholder.markdown(
                render_pipeline(
                    active_stage=active_stage,
                    completed=completed,
                    durations=durations,
                    failed_stage=failed_stage,
                ),
                unsafe_allow_html=True,
            )
            progress = round(100 * len(completed) / len(STAGES))
            progress_placeholder.progress(
                progress,
                text=message or f"{len(completed)} of {len(STAGES)} stages complete",
            )

        def begin_stage(stage):
            run_context["active_stage"] = stage
            run_context["started_at"] = time.perf_counter()
            stage_number = next(
                index for index, item in enumerate(STAGES, start=1) if item[0] == stage
            )
            update_pipeline(
                active_stage=stage,
                message=f"Stage {stage_number} of {len(STAGES)} · {dict((key, title) for key, title, _ in STAGES)[stage]}",
            )

        def finish_stage(stage):
            started_at = run_context["started_at"]
            if started_at is not None:
                durations[stage] = time.perf_counter() - started_at
            completed.add(stage)
            run_context["active_stage"] = None
            run_context["started_at"] = None
            update_pipeline(message=f"{len(completed)} of {len(STAGES)} stages complete")

        try:
            begin_stage("search")
            with st.spinner("Searching for recent, relevant research..."):
                search_agent = build_search_agent()
                search_result = search_agent.invoke(
                    {
                        "messages": [
                            (
                                "user",
                                f"Find recent, reliable and detailed information about: {topic_value}",
                            )
                        ]
                    }
                )
                results["search"] = agent_messages_to_text(search_result["messages"])
            finish_stage("search")

            begin_stage("reader")
            with st.spinner("Reading a relevant source for deeper context..."):
                reader_agent = build_reader_agent()
                reader_result = reader_agent.invoke(
                    {
                        "messages": [
                            (
                                "user",
                                f"Based on the following search results about '{topic_value}', "
                                "pick the most relevant URL and scrape it for deeper content.\n\n"
                                f"Search Results:\n{results['search'][:800]}",
                            )
                        ]
                    }
                )
                results["reader"] = agent_messages_to_text(reader_result["messages"])
            finish_stage("reader")

            begin_stage("writer")
            with st.spinner("Synthesizing findings into a research report..."):
                research = (
                    f"SEARCH RESULTS:\n{results['search']}\n\n"
                    f"DETAILED SCRAPED CONTENT:\n{results['reader']}"
                )
                results["writer"] = build_writer_chain().invoke(
                    {"topic": topic_value, "research": research}
                )
            finish_stage("writer")

            begin_stage("critic")
            with st.spinner("Reviewing the report for strengths and gaps..."):
                results["critic"] = build_critic_chain().invoke(
                    {"research": research, "report": results["writer"]}
                )
            finish_stage("critic")
        except Exception as exc:
            failed_stage = run_context["active_stage"]
            if failed_stage and run_context["started_at"] is not None:
                durations[failed_stage] = time.perf_counter() - run_context["started_at"]
            stage_title = next(
                (title for key, title, _ in STAGES if key == failed_stage),
                "unknown stage",
            )
            update_pipeline(
                failed_stage=failed_stage,
                message=f"Run stopped during {stage_title} · {len(completed)} of {len(STAGES)} stages complete",
            )
            st.error(f"The research run stopped before completion: {exc}")


results = st.session_state["results"]
for content_key in ("search", "reader", "writer"):
    if content_key in results:
        results[content_key] = message_content_to_text(results[content_key])

if results:
    research_text = "\n".join(
        results.get(key, "") for key in ("search", "reader")
    )
    source_urls = list(
        dict.fromkeys(
            url.rstrip(".,;:")
            for url in re.findall(r'https?://[^\s<>"\]\)]+', research_text)
        )
    )
    report_words = len(results.get("writer", "").split())
    elapsed_seconds = sum(st.session_state["stage_durations"].values())

    st.markdown(
        """
        <div class="section-head">
            <h2>Research output</h2>
            <span class="section-caption">A structured report with a source-grounded review</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    metric_cols = st.columns(3)
    with metric_cols[0]:
        st.metric("Source links found", len(source_urls))
    with metric_cols[1]:
        st.metric("Report length", f"{report_words:,} words")
    with metric_cols[2]:
        st.metric("Pipeline time", f"{elapsed_seconds:.1f}s")

    if "writer" in results:
        st.markdown(
            f"""
            <div class="result-shell">
                <div class="meta-label">Research report</div>
                <h3 class="result-title">{escape(st.session_state["research_topic"])}</h3>
                <div class="result-subtitle">SCoRe · Evidence-led synthesis</div>
                <div class="result-divider"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(results["writer"])
        slug = re.sub(r"[^a-z0-9]+", "-", st.session_state["research_topic"].lower()).strip("-")
        st.download_button(
            "Download report as Markdown",
            data=results["writer"],
            file_name=f"score-research-{slug or int(time.time())}.md",
            mime="text/markdown",
        )
    else:
        st.info("The run stopped before a report was drafted. Completed research stages are available below.")

    if "critic" in results:
        review = critic_review_to_text(results["critic"])
        score_match = re.search(r"(?im)^Score:\s*(\d+)\s*/\s*10\s*$", review)
        score_label = f"{score_match.group(1)}/10" if score_match else "—"
        st.markdown(
            """
            <div class="section-head">
                <h2>Critic assessment</h2>
                <span class="section-caption">A strict, evidence-grounded review</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="review-score">
                <div class="review-score-number">{score_label}</div>
                <div class="review-score-copy"><strong>Overall quality score</strong><br>
                Calibrated against evidence, source traceability, completeness, and clarity.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(review)

    if "search" in results or "reader" in results:
        with st.expander("Research evidence", expanded=False):
            if "search" in results:
                st.markdown("**Search agent findings**")
                st.markdown(results["search"])
            if "reader" in results:
                st.markdown("**Reader agent notes**")
                st.markdown(results["reader"])

st.markdown(
    """
    <div class="footer">
        <span>SCoRe · A Search-Critique-Orchestrated research framework</span>
        <span>Built with LangChain LCEL + Streamlit</span>
    </div>
    """,
    unsafe_allow_html=True,
)
