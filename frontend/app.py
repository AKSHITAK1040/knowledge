"""Streamlit frontend for KnowledgeOS Quiz Generator — v2.0.

UI Design Principles
--------------------
- Progressive disclosure: basic actions are front-and-centre; advanced features
  (agent trace, analytics, architecture) are in dedicated tabs.
- Every learning interaction shows grounding status and source citations,
  building trust in AI-generated content.
- Colour-coded confidence badges give instant quality feedback.
- The demo tab provides a one-click judge walkthrough.
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

import requests
import streamlit as st


BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="KnowledgeOS Quiz Generator",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "KnowledgeOS Quiz Generator v2.0 — AI-powered multi-agent learning platform.",
    },
)

# ---------------------------------------------------------------------------
# Custom CSS — premium dark theme
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    /* Hide Streamlit default menu */
    #MainMenu, footer {visibility: hidden;}

    /* --- Typography --- */
    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }

    /* --- Header --- */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .main-header h1 { color: #e2e8f0; margin: 0; font-size: 1.8rem; }
    .main-header p  { color: #94a3b8; margin: 0.25rem 0 0; font-size: 0.9rem; }

    /* --- Metric badges --- */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        margin: 2px;
    }
    .badge-green  { background: #166534; color: #bbf7d0; }
    .badge-yellow { background: #854d0e; color: #fef9c3; }
    .badge-red    { background: #7f1d1d; color: #fecaca; }
    .badge-blue   { background: #1e3a5f; color: #bfdbfe; }

    /* --- Question cards --- */
    .q-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }
    .q-card:hover { border-color: #3b82f6; transition: border-color 0.2s; }

    /* --- Bloom tag --- */
    .bloom-tag {
        display: inline-block;
        background: #312e81;
        color: #c7d2fe;
        border-radius: 4px;
        padding: 2px 8px;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* --- Confidence bar --- */
    .conf-bar-wrap { height: 6px; background: #334155; border-radius: 3px; margin: 4px 0; }
    .conf-bar-fill { height: 6px; border-radius: 3px; }

    /* --- Agent trace --- */
    .trace-item {
        border-left: 3px solid #3b82f6;
        padding: 4px 10px;
        margin-bottom: 6px;
        font-size: 0.84rem;
        color: #94a3b8;
    }
    .trace-item strong { color: #e2e8f0; }

    /* --- Flash card --- */
    .flashcard {
        background: linear-gradient(135deg, #1e3a5f, #1a1a2e);
        border: 1px solid #3b82f6;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        min-height: 120px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def api_get(path: str, timeout: int = 8) -> tuple[dict[str, Any] | None, str | None]:
    try:
        r = requests.get(f"{BACKEND_URL}{path}", timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except requests.RequestException as exc:
        return None, str(exc)


def api_post(
    path: str, payload: dict[str, Any], timeout: int = 90
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        r = requests.post(f"{BACKEND_URL}{path}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except requests.RequestException as exc:
        detail = ""
        if getattr(exc, "response", None) is not None:
            try:
                detail = exc.response.json().get("detail", exc.response.text)  # type: ignore
            except Exception:
                detail = getattr(exc.response, "text", "")
        return None, f"{exc} — {detail}".strip(" —")


def upload_file(uploaded_file: Any) -> tuple[dict[str, Any] | None, str | None]:
    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }
    try:
        r = requests.post(f"{BACKEND_URL}/documents/upload", files=files, timeout=120)
        r.raise_for_status()
        return r.json(), None
    except requests.RequestException as exc:
        detail = getattr(exc, "response", None)
        detail = getattr(detail, "text", "") if detail else ""
        return None, f"{exc} {detail}".strip()


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def init_state() -> None:
    defaults = {
        "session_id": f"ks-{uuid.uuid4().hex[:10]}",
        "messages": [],
        "last_response": None,
        "last_assessment": None,
        "last_quiz": None,
        "last_report": None,
        "quiz_answers": {},
        "flashcards": [],
        "practice_qs": [],
        "current_flashcard_idx": 0,
        "show_flashcard_back": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()

# ---------------------------------------------------------------------------
# Fetch health & documents
# ---------------------------------------------------------------------------

health, health_error = api_get("/health")
documents_resp, _ = api_get("/documents")
documents: list[str] = (documents_resp or {}).get("documents", [])


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🧠 KnowledgeOS")
    st.caption(f"Session: `{st.session_state.session_id}`")
    st.divider()

    # Health indicator
    if health_error:
        st.error("🔴 API Offline")
        st.caption(health_error)
    else:
        st.success("🟢 API Connected")
        vs = (health or {}).get("vector_database", {})
        llm = (health or {}).get("llm", {})
        st.caption(f"🗄 Vector: `{vs.get('provider', 'unknown')}`")
        st.caption(f"🤖 LLM: `{llm.get('mode', 'unknown')}` / `{llm.get('model', '')}`")
        uptime = (health or {}).get("uptime_seconds", 0)
        st.caption(f"⏱ Uptime: {int(uptime // 60)}m {int(uptime % 60)}s")
        if vs.get("provider") == "in_memory":
            st.warning("⚠ In-memory fallback active (Milvus unavailable)")

    st.divider()

    # Document upload
    st.subheader("📁 Documents")
    uploaded_files = st.file_uploader(
        "Upload study material",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
        help="Supported: PDF, TXT, Markdown, DOCX (max 50 MB)",
    )
    if st.button("⚡ Ingest", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Choose at least one file.")
        else:
            for uf in uploaded_files:
                with st.spinner(f"Processing {uf.name}…"):
                    result, error = upload_file(uf)
                if error:
                    st.error(f"❌ {uf.name}: {error}")
                else:
                    st.success(
                        f"✅ **{result['document_name']}** — "
                        f"{result['chunks_created']} chunks | "
                        f"difficulty: {result.get('estimated_difficulty', '?')}"
                    )
                    if result.get("extracted_topics"):
                        st.caption("Topics: " + ", ".join(result["extracted_topics"][:4]))

    if documents:
        st.caption("**Indexed documents:**")
        for doc in documents:
            st.markdown(f"- `{doc}`")
    else:
        st.caption("_No documents indexed yet._")

    st.divider()
    if st.button("🗑 Clear conversation", use_container_width=True):
        api_post(f"/conversation/{st.session_state.session_id}/clear", {})
        st.session_state.messages = []
        st.session_state.last_response = None
        st.session_state.last_assessment = None
        st.rerun()


# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------

st.markdown("""
<div class="main-header">
  <h1>🧠 KnowledgeOS Quiz Generator</h1>
  <p>Multi-Agent AI Platform · Converts study material into grounded quizzes, flashcards & practice questions</p>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

(
    tab_quiz,
    tab_flash,
    tab_practice,
    tab_chat,
    tab_perf,
    tab_trace,
    tab_arch,
    tab_demo,
) = st.tabs([
    "🎯 Quiz",
    "🃏 Flashcards",
    "✏️ Practice",
    "💬 Chat",
    "📊 Performance",
    "🔍 Agent Trace",
    "🏗 Architecture",
    "🚀 Demo",
])


# ===========================================================================
# TAB: QUIZ
# ===========================================================================

def _confidence_badge(score: int) -> str:
    if score >= 75:
        cls = "badge-green"
    elif score >= 50:
        cls = "badge-yellow"
    else:
        cls = "badge-red"
    return f'<span class="badge {cls}">Confidence: {score}%</span>'


def _validation_badge(status: str) -> str:
    icons = {
        "grounded": ("badge-green", "✅ Grounded"),
        "partially_grounded": ("badge-yellow", "⚡ Partially Grounded"),
        "insufficient_context": ("badge-red", "❌ Insufficient Context"),
    }
    cls, label = icons.get(status, ("badge-blue", status.replace("_", " ").title()))
    return f'<span class="badge {cls}">{label}</span>'


def _bloom_tag(level: str) -> str:
    return f'<span class="bloom-tag">Bloom: {level}</span>'


with tab_quiz:
    st.subheader("🎯 Generate a Grounded Quiz")

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        selected_doc = st.selectbox(
            "Document",
            options=documents or ["(upload a document first)"],
            key="quiz_doc",
        )
    with c2:
        q_count = st.slider("Questions", 1, 15, 5, key="quiz_count")
    with c3:
        q_difficulty = st.selectbox(
            "Difficulty", ["easy", "medium", "hard", "adaptive"], index=1, key="quiz_diff"
        )

    c4, c5, c6 = st.columns([2, 2, 2])
    with c4:
        q_type = st.selectbox(
            "Type", ["multiple_choice", "true_false", "short_answer", "mixed"],
            key="quiz_type",
        )
    with c5:
        q_level = st.selectbox(
            "Bloom's Level",
            ["remember", "understand", "apply", "analyze", "evaluate"],
            index=1,
            key="quiz_bloom",
        )
    with c6:
        q_topic = st.text_input("Topic filter", "All Topics", key="quiz_topic")

    incl_hints = st.checkbox("Include hints", value=False, key="quiz_hints")

    if st.button("⚡ Generate Quiz", type="primary", use_container_width=True, key="gen_quiz"):
        if not documents:
            st.error("Upload a document first.")
        else:
            with st.spinner("Routing through agents… generating grounded quiz…"):
                t0 = time.time()
                result, error = api_post(
                    "/quiz/generate",
                    {
                        "session_id": st.session_state.session_id,
                        "document_name": selected_doc,
                        "question_count": q_count,
                        "question_type": q_type,
                        "difficulty": q_difficulty,
                        "topic": q_topic,
                        "learning_level": q_level,
                        "include_hints": incl_hints,
                    },
                )
            if error:
                st.error(f"Generation failed: {error}")
            else:
                st.session_state.last_quiz = result
                st.session_state.last_response = result
                st.session_state.quiz_answers = {}
                elapsed = round(time.time() - t0, 1)
                st.success(
                    f"Quiz `{result['quiz_id']}` generated in {elapsed}s — "
                    f"{len(result.get('questions', []))} questions"
                )

    # Render quiz
    quiz = st.session_state.last_quiz
    if quiz:
        q_list = quiz.get("questions", [])
        qs = quiz.get("questions", [])
        quality = quiz.get("ai_quality", {})

        # Quality row
        st.markdown("---")
        st.markdown(
            _confidence_badge(quiz.get("confidence_score", 0))
            + " "
            + _validation_badge(quiz.get("validation_status", ""))
            + f' <span class="badge badge-blue">Grounding: {quality.get("grounding", 0)}%</span>'
            + f' <span class="badge badge-blue">Citations: {quality.get("citation_quality", 0)}%</span>'
            + f' <span class="badge badge-blue">Diversity: {quality.get("diversity_score", 0)}%</span>',
            unsafe_allow_html=True,
        )
        st.caption(f"*{quiz.get('validation_reason', '')}*")
        st.caption(
            f"⏱ Estimated completion: ~{quiz.get('estimated_completion_minutes', len(qs)*2)} min"
        )

        st.markdown("### Questions")
        all_answered = True
        for idx, q in enumerate(qs, start=1):
            with st.expander(
                f"Q{idx}. {q['question'][:80]}{'…' if len(q['question'])>80 else ''}",
                expanded=idx == 1,
            ):
                st.markdown(
                    _bloom_tag(q.get("bloom_level", "understand"))
                    + f' <span class="badge badge-blue">Difficulty: {q.get("difficulty", "medium")}</span>'
                    + f' <span class="badge badge-blue">Topic: {q.get("topic", "")}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"**{q['question']}**")

                q_type_val = q.get("question_type", "multiple_choice")
                if q_type_val == "multiple_choice":
                    answer = st.radio(
                        "Choose an answer:",
                        options=q.get("options", []),
                        key=f"ans_{q['id']}",
                        label_visibility="collapsed",
                    )
                    st.session_state.quiz_answers[q["id"]] = answer or ""
                elif q_type_val == "true_false":
                    answer = st.radio(
                        "True or False?",
                        ["True", "False"],
                        key=f"ans_{q['id']}",
                        label_visibility="collapsed",
                    )
                    st.session_state.quiz_answers[q["id"]] = answer or ""
                else:
                    answer = st.text_area(
                        "Your answer:",
                        key=f"ans_{q['id']}",
                        height=80,
                        label_visibility="collapsed",
                    )
                    st.session_state.quiz_answers[q["id"]] = answer or ""

                if not st.session_state.quiz_answers.get(q["id"]):
                    all_answered = False

                if incl_hints and q.get("hint"):
                    with st.expander("💡 Hint"):
                        st.info(q["hint"])

                src = q.get("source_reference", {})
                st.caption(
                    f"📖 {src.get('document_name', '')} · p.{src.get('page_number', '')} · "
                    f"chunk `{src.get('chunk_id', '')}`"
                )

        if qs:
            if st.button(
                "📨 Submit Quiz",
                type="primary",
                use_container_width=True,
                key="submit_quiz",
            ):
                with st.spinner("Grading…"):
                    report, err = api_post(
                        f"/quiz/{quiz['quiz_id']}/submit",
                        {
                            "session_id": st.session_state.session_id,
                            "answers": st.session_state.quiz_answers,
                        },
                    )
                if err:
                    st.error(f"Submission failed: {err}")
                else:
                    st.session_state.last_report = report
                    st.success(f"✅ Score: **{report['score']}%** ({report['correct_answers']}/{report['questions_attempted']} correct)")
                    st.balloons()
                    st.info("Head to the **📊 Performance** tab for detailed analytics and your learning path.")


# ===========================================================================
# TAB: FLASHCARDS
# ===========================================================================

with tab_flash:
    st.subheader("🃏 Spaced Repetition Flashcards")

    c1, c2, c3 = st.columns(3)
    with c1:
        fc_doc = st.selectbox("Document", documents or ["(upload first)"], key="fc_doc")
    with c2:
        fc_count = st.slider("Cards", 3, 20, 6, key="fc_count")
    with c3:
        fc_topic = st.text_input("Topic", "All Topics", key="fc_topic")

    if st.button("🃏 Generate Flashcards", type="primary", use_container_width=True, key="gen_fc"):
        with st.spinner("Generating flashcards…"):
            result, error = api_post(
                "/flashcards/generate",
                {
                    "session_id": st.session_state.session_id,
                    "document_name": fc_doc,
                    "count": fc_count,
                    "topic": fc_topic,
                },
            )
        if error:
            st.error(f"Failed: {error}")
        else:
            st.session_state.flashcards = result.get("cards", [])
            st.session_state.current_flashcard_idx = 0
            st.session_state.show_flashcard_back = False
            st.success(f"Generated {len(st.session_state.flashcards)} flashcards!")

    cards = st.session_state.flashcards
    if cards:
        idx = st.session_state.current_flashcard_idx % len(cards)
        card = cards[idx]
        st.markdown(f"**Card {idx+1} of {len(cards)}** · Topic: `{card.get('topic', '')}`")

        show_back = st.session_state.show_flashcard_back
        st.markdown(
            f"""<div class="flashcard">
              <p style="color:#94a3b8;font-size:0.8rem;margin-bottom:8px;">
                {'ANSWER' if show_back else 'QUESTION'}
              </p>
              <p style="color:#e2e8f0;font-size:1.05rem;font-weight:500;">
                {card.get('back') if show_back else card.get('front')}
              </p>
              {'<p style="color:#64748b;font-size:0.78rem;margin-top:12px;">'+card.get("mnemonic_hint","")+"</p>" if show_back and card.get("mnemonic_hint") else ""}
            </div>""",
            unsafe_allow_html=True,
        )

        b1, b2, b3, b4, b5 = st.columns(5)
        with b1:
            if st.button("👁 Flip", use_container_width=True, key="fc_flip"):
                st.session_state.show_flashcard_back = not show_back
                st.rerun()
        if show_back:
            rating_map = {"Again 😰": "again", "Hard 😓": "hard", "Good 🙂": "good", "Easy 😄": "easy"}
            with b2:
                if st.button("Again 😰", use_container_width=True, key="fc_again"):
                    st.session_state.current_flashcard_idx = (idx + 1) % len(cards)
                    st.session_state.show_flashcard_back = False
                    st.rerun()
            with b3:
                if st.button("Good 🙂", use_container_width=True, key="fc_good"):
                    st.session_state.current_flashcard_idx = (idx + 1) % len(cards)
                    st.session_state.show_flashcard_back = False
                    st.rerun()
            with b4:
                if st.button("Easy 😄", use_container_width=True, key="fc_easy"):
                    st.session_state.current_flashcard_idx = (idx + 1) % len(cards)
                    st.session_state.show_flashcard_back = False
                    st.rerun()

        # Citation
        src = card.get("source_reference", {})
        st.caption(
            f"📖 {src.get('document_name', '')} · p.{src.get('page_number', '')} · "
            f"chunk `{src.get('chunk_id', '')}`"
        )
        if src.get("text_preview"):
            with st.expander("Source excerpt"):
                st.write(src["text_preview"])


# ===========================================================================
# TAB: PRACTICE
# ===========================================================================

with tab_practice:
    st.subheader("✏️ Open-Ended Practice Questions")
    c1, c2, c3 = st.columns(3)
    with c1:
        pq_doc = st.selectbox("Document", documents or ["(upload first)"], key="pq_doc")
    with c2:
        pq_count = st.slider("Questions", 2, 15, 5, key="pq_count")
    with c3:
        pq_diff = st.selectbox("Difficulty", ["easy", "medium", "hard"], index=1, key="pq_diff")
    pq_topic = st.text_input("Topic", "All Topics", key="pq_topic")

    if st.button("✏️ Generate Practice Questions", type="primary", use_container_width=True, key="gen_pq"):
        with st.spinner("Generating…"):
            result, error = api_post(
                "/practice/generate",
                {
                    "session_id": st.session_state.session_id,
                    "document_name": pq_doc,
                    "count": pq_count,
                    "topic": pq_topic,
                    "difficulty": pq_diff,
                },
            )
        if error:
            st.error(f"Failed: {error}")
        else:
            st.session_state.practice_qs = result.get("questions", [])
            st.success(f"Generated {len(st.session_state.practice_qs)} practice questions!")

    for i, pq in enumerate(st.session_state.practice_qs, start=1):
        with st.expander(f"Q{i}. {pq['prompt'][:70]}…", expanded=i == 1):
            st.markdown(
                _bloom_tag(pq.get("bloom_level", "apply"))
                + f' <span class="badge badge-blue">Difficulty: {pq.get("difficulty","medium")}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**{pq['prompt']}**")
            if pq.get("scenario"):
                st.info(f"📋 Scenario: {pq['scenario']}")
            st.text_area("Your answer:", key=f"pq_ans_{i}", height=100)
            with st.expander("💡 Expected answer & explanation"):
                st.markdown(f"**Expected:** {pq.get('expected_answer', '')}")
                st.markdown(f"**Explanation:** {pq.get('explanation', '')}")
                rubric = pq.get("rubric_points", [])
                if rubric:
                    st.markdown("**Rubric:**")
                    for point in rubric:
                        st.markdown(f"- {point}")
            src = pq.get("source_reference", {})
            st.caption(
                f"📖 {src.get('document_name', '')} · p.{src.get('page_number', '')} · "
                f"chunk `{src.get('chunk_id', '')}`"
            )


# ===========================================================================
# TAB: CHAT
# ===========================================================================

with tab_chat:
    st.subheader("💬 Document Q&A with Citations")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if prompt := st.chat_input("Ask a question about the uploaded documents…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.spinner("Thinking…"):
            response, error = api_post(
                "/chat",
                {"session_id": st.session_state.session_id, "query": prompt},
            )
        if error:
            st.session_state.messages.append(
                {"role": "assistant", "content": f"⚠ Request failed: {error}"}
            )
        else:
            st.session_state.last_response = response
            st.session_state.messages.append(
                {"role": "assistant", "content": response.get("answer", "")}
            )
        st.rerun()

    last = st.session_state.last_response
    if last and "answer" in last:
        st.markdown("---")
        st.markdown(
            _confidence_badge(last.get("confidence_score", 0))
            + " "
            + _validation_badge(last.get("validation_status", "")),
            unsafe_allow_html=True,
        )
        st.caption(last.get("validation_reason", ""))
        citations = last.get("citations", [])
        if citations:
            with st.expander(f"📚 {len(citations)} source citation(s)"):
                for c in citations:
                    st.markdown(
                        f"- **{c['document_name']}** p.{c['page_number']} · `{c['chunk_id']}`"
                    )
                    if c.get("text_preview"):
                        st.caption(f"> {c['text_preview'][:150]}")


# ===========================================================================
# TAB: PERFORMANCE
# ===========================================================================

with tab_perf:
    st.subheader("📊 Performance Analytics")

    report = st.session_state.last_report
    if not report:
        st.info("Complete a quiz to see your performance analytics.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Score", f"{report['score']}%")
        c2.metric("Correct", f"{report['correct_answers']}/{report['questions_attempted']}")
        c3.metric("Percentile", f"~{report.get('percentile_estimate', 50)}th")
        if report.get("elapsed_seconds"):
            c4.metric("Time", f"{report['elapsed_seconds']}s")

        # Topic performance chart
        topic_perf = report.get("topic_performance", [])
        if topic_perf:
            st.markdown("#### Topic Breakdown")
            for tp in topic_perf:
                col_a, col_b = st.columns([3, 1])
                with col_a:
                    st.progress(tp["accuracy"] / 100, text=f"{tp['topic']}")
                with col_b:
                    st.caption(f"{tp['correct']}/{tp['attempted']} ({tp['accuracy']}%)")

        # Difficulty breakdown
        diff_perf = report.get("difficulty_performance", [])
        if diff_perf:
            st.markdown("#### By Difficulty")
            for dp in diff_perf:
                st.caption(f"**{dp['topic'].title()}**: {dp['accuracy']}% ({dp['correct']}/{dp['attempted']})")

        if report.get("weakest_topics"):
            st.warning(f"⚡ Weakest area: **{report['weakest_topics'][0]}**")
        if report.get("strongest_topics"):
            st.success(f"🏆 Strongest area: **{report['strongest_topics'][0]}**")

        st.markdown("#### Recommended Study Plan")
        st.info(report.get("study_plan", ""))

        # Learning Path
        learning_path = report.get("learning_path", [])
        if learning_path:
            st.markdown("#### 🗺 Personalised Learning Path")
            for step in learning_path:
                icon = {
                    "flashcard": "🃏",
                    "quiz": "🎯",
                    "practice": "✏️",
                    "reading": "📖",
                }.get(step.get("resource_type", ""), "📌")
                st.markdown(
                    f"**Step {step['step']}** {icon} {step['action']} "
                    f"· ~{step.get('estimated_minutes', 5)} min "
                    f"· {step.get('difficulty', 'medium')}"
                )

        # Incorrect questions
        incorrect = report.get("incorrect_questions", [])
        if incorrect:
            with st.expander(f"❌ {len(incorrect)} incorrect question(s) — click to review"):
                for q in incorrect:
                    st.markdown(f"**{q['question']}**")
                    st.error(f"Correct answer: {q['correct_answer']}")
                    st.caption(q.get("explanation", ""))
                    st.divider()


# ===========================================================================
# TAB: AGENT TRACE
# ===========================================================================

with tab_trace:
    st.subheader("🔍 Multi-Agent Orchestration Trace")
    last = st.session_state.last_response or st.session_state.last_quiz
    trace = (last or {}).get("agent_trace", [])
    if not trace:
        st.info("Generate a quiz or ask a question to see the agent workflow.")
    else:
        st.caption(f"**{len(trace)} agent events** — LangGraph StateGraph execution")
        for i, event in enumerate(trace, start=1):
            ts = event.get("timestamp", "")
            ts_fmt = ts.split("T")[1][:8] if "T" in ts else ""
            st.markdown(
                f"""<div class="trace-item">
                  <strong>#{i} {event['agent'].replace('_', ' ').title()}</strong>
                  {'<span style="color:#64748b;font-size:0.75rem;float:right">'+ts_fmt+'</span>' if ts_fmt else ''}
                  <br/>{event.get('status','').title()} — {event.get('message','')}
                </div>""",
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB: ARCHITECTURE
# ===========================================================================

with tab_arch:
    st.subheader("🏗 System Architecture & Design Decisions")
    arch_data, err = api_get("/architecture", timeout=10)
    if err:
        st.error(f"Could not fetch architecture data: {err}")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Stack")
            st.markdown(f"- **Agents**: {arch_data.get('agent_count')} specialised agents")
            st.markdown(f"- **Workflow**: {arch_data.get('workflow_engine')}")
            st.markdown(f"- **Vector Store**: {arch_data.get('vector_store')}")
            st.markdown(f"- **LLM**: {arch_data.get('llm_backend')}")
            st.markdown(f"- **Embeddings**: {arch_data.get('embedding_model')}")
            st.markdown(f"- **Persistence**: {arch_data.get('data_persistence')}")
        with c2:
            st.markdown("#### Component Health")
            for comp in arch_data.get("components", []):
                icon = "🟢" if comp["status"] == "healthy" else ("🟡" if comp["status"] == "degraded" else "🔴")
                st.markdown(f"{icon} **{comp['name']}** — {comp.get('detail','')}")

        st.markdown("#### 🔐 Security & PII")
        for note in arch_data.get("security_notes", []):
            st.markdown(f"- {note}")

        st.markdown("#### 🧠 Design Decisions")
        for dec in arch_data.get("design_decisions", []):
            st.markdown(f"- {dec}")

        st.markdown("#### Architecture Diagram")
        st.code("""
  User ──► Streamlit UI ──► FastAPI Backend
                               │
              ┌────────────────┼────────────────┐
              │                │                │
        Router Agent    Memory Agent    Ingestion Agent
              │                │                │
        Retrieval Agent ──► Vector Store (Milvus / In-Memory)
              │
        Answer Agent ──► LLM (OpenAI / Mock)
              │
        Validation Agent ──► Confidence Scoring
              │
        Assessment Agent ──► Quiz / Flashcard / Practice
              │
        SQLite Memory ──► Sessions / Analytics / Learning Path
        """, language="text")


# ===========================================================================
# TAB: DEMO
# ===========================================================================

with tab_demo:
    st.subheader("🚀 One-Click Hackathon Demo")
    st.markdown("""
    This tab demonstrates the full **KnowledgeOS Quiz Generator** pipeline in a single click:
    
    1. 📄 Ingests the bundled sample document (`database_unit_3.txt`)
    2. 🤖 Routes through all 7 specialised agents via LangGraph
    3. 🎯 Generates a 5-question adaptive mixed quiz with source citations
    4. 📊 Shows AI quality metrics, Bloom's levels, and grounding score
    """)

    if st.button("🚀 Run Demo", type="primary", use_container_width=True, key="run_demo"):
        with st.spinner("Running full multi-agent pipeline…"):
            t0 = time.time()
            result, error = api_post("/demo/generate", {})
        if error:
            st.error(f"Demo failed: {error}")
        else:
            st.session_state.last_quiz = result
            st.session_state.last_response = result
            elapsed = round(time.time() - t0, 1)
            st.success(f"✅ Demo quiz generated in **{elapsed}s**!")

            # Show summary
            qs = result.get("questions", [])
            quality = result.get("ai_quality", {})
            st.markdown(
                _confidence_badge(result.get("confidence_score", 0))
                + " "
                + _validation_badge(result.get("validation_status", ""))
                + f' <span class="badge badge-blue">Grounding: {quality.get("grounding", 0)}%</span>'
                + f' <span class="badge badge-blue">Citations: {quality.get("citation_quality", 0)}%</span>',
                unsafe_allow_html=True,
            )

            overview = result.get("document_overview") or {}
            if overview:
                st.info(
                    f"📄 **{overview.get('document_name','')}** · "
                    f"{overview.get('pages',0)} pages · "
                    f"{overview.get('chunks',0)} chunks · "
                    f"Difficulty: {overview.get('estimated_difficulty','')} · "
                    f"Topics: {', '.join(overview.get('extracted_topics', [])[:3])}"
                )

            for i, q in enumerate(qs, start=1):
                with st.expander(f"Q{i}. {q['question'][:90]}…", expanded=i == 1):
                    st.markdown(
                        _bloom_tag(q.get("bloom_level", "understand"))
                        + f' <span class="badge badge-blue">Type: {q.get("question_type","")}</span>'
                        + f' <span class="badge badge-blue">Difficulty: {q.get("difficulty","")}</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"**{q['question']}**")
                    for opt in q.get("options", []):
                        check = "✅" if opt == q.get("correct_answer") else "⬜"
                        st.markdown(f"{check} {opt}")
                    st.success(f"**Answer:** {q['correct_answer']}")
                    st.caption(f"**Explanation:** {q.get('explanation', '')}")
                    src = q.get("source_reference", {})
                    st.caption(
                        f"📖 {src.get('document_name','')} · p.{src.get('page_number','')} · `{src.get('chunk_id','')}`"
                    )

            st.markdown("#### Agent Trace")
            for event in result.get("agent_trace", []):
                st.markdown(
                    f'<div class="trace-item"><strong>{event["agent"].replace("_"," ").title()}</strong> — {event["message"]}</div>',
                    unsafe_allow_html=True,
                )

            st.info("💡 Switch to the **🎯 Quiz** tab to take this quiz and see your **📊 Performance** report.")
