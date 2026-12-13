"""
app.py - Streamlit chat interface for the College FAQ RAG chatbot.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import html
import os

import streamlit as st

import rag_engine as rag

# --------------------------------------------------------------------------- #
# Page setup + styling
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="College FAQ Chatbot", page_icon="🎓", layout="centered",
                   initial_sidebar_state="expanded")

CUSTOM_CSS = """
<style>
.hero {background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
       padding: 1.4rem 1.6rem; border-radius: 16px; color: #fff; margin-bottom: .8rem;}
.hero h1 {margin: 0; font-size: clamp(1.4rem, 4vw, 2rem); color: #fff; padding: 0;}
.hero p  {margin: .3rem 0 0 0; opacity: .92; font-size: clamp(.85rem, 2.4vw, 1rem);}
.demo-note {border-left: 4px solid #f59e0b; background: rgba(245,158,11,.12);
            padding: .55rem .8rem; border-radius: 8px; font-size: .85rem; margin-bottom: 1rem;}
.src-card {border: 1px solid rgba(128,128,128,.35); border-radius: 12px;
           padding: .65rem .85rem; margin-bottom: .6rem; background: rgba(128,128,128,.07);}
.src-head {display: flex; justify-content: space-between; gap: .5rem; flex-wrap: wrap;
           font-size: .8rem; opacity: .85; margin-bottom: .25rem;}
.pill {border-radius: 999px; padding: 1px 10px; font-weight: 600; font-size: .78rem; color: #fff;}
.pill.hi {background: #16a34a;} .pill.mid {background: #d97706;} .pill.lo {background: #dc2626;}
.bar {height: 6px; border-radius: 6px; background: rgba(128,128,128,.25); margin: .3rem 0 .5rem 0;}
.bar > span {display: block; height: 100%; border-radius: 6px;
             background: linear-gradient(90deg, #6366f1, #ec4899);}
.src-q {font-weight: 600; margin-bottom: .15rem;} .src-a {font-size: .9rem; opacity: .92;}
.badge-refuse {display:inline-block; font-size:.75rem; padding:1px 8px; border-radius:999px;
               background: rgba(220,38,38,.15); color:#dc2626; margin-top:.3rem;}
@media (max-width: 640px) {.hero {padding: 1rem;} .src-card {padding: .5rem .6rem;}}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SAMPLE_QUESTIONS = [
    "What are the library timings?",
    "How much is the hostel fee?",
    "What attendance do I need for exams?",
    "Which sports facilities are there?",
    "Who is the principal of the college?",   # intentionally NOT in the dataset
]


# --------------------------------------------------------------------------- #
# Cached resources (built once per server process, not on every rerun)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading dataset and building the FAISS index "
                                "(first run downloads the embedding model)...")
def get_engine() -> rag.RAGEngine:
    return rag.build_engine()


@st.cache_resource(show_spinner=False)
def get_llm(model: str) -> rag.GroqLLM:
    return rag.create_llm(model)


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
def score_class(score: float, threshold: float) -> str:
    if score >= max(threshold + 0.2, 0.5):
        return "hi"
    return "mid" if score >= threshold else "lo"


def render_sources(sources: list[rag.RetrievedRecord], threshold: float) -> None:
    """Show retrieved records with similarity scores (all text is HTML-escaped)."""
    if not sources:
        return
    with st.expander(f"📚 Retrieved sources ({len(sources)})"):
        for s in sources:
            pct = max(0.0, min(1.0, s.score)) * 100
            st.markdown(
                f"""<div class="src-card">
                <div class="src-head"><span>#{s.rank} &middot; Record ID {s.id}</span>
                <span class="pill {score_class(s.score, threshold)}">similarity {s.score:.3f}</span></div>
                <div class="bar"><span style="width:{pct:.0f}%"></span></div>
                <div class="src-q">{html.escape(s.question)}</div>
                <div class="src-a">{html.escape(s.answer)}</div></div>""",
                unsafe_allow_html=True,
            )


def render_message(msg: dict, threshold: float, show_sources: bool) -> None:
    with st.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "🎓"):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("error"):
                return
            if not msg.get("grounded", True):
                st.markdown('<span class="badge-refuse">not found in dataset</span>',
                            unsafe_allow_html=True)
            if show_sources:
                render_sources(msg.get("sources", []), threshold)


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending", None)

# --------------------------------------------------------------------------- #
# Load the engine (with friendly errors)
# --------------------------------------------------------------------------- #
try:
    engine = get_engine()
except rag.RAGError as exc:
    st.error(f"⚠️ Could not start the chatbot: {exc}")
    st.stop()
except Exception as exc:  # last-resort guard so users never see a raw traceback
    st.error(f"⚠️ Unexpected startup error: {exc}")
    st.stop()

rag.load_env()
api_key_present = bool(os.getenv("GROQ_API_KEY", "").strip())

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Settings")
    model = st.selectbox("Groq model", rag.AVAILABLE_GROQ_MODELS,
                         index=rag.AVAILABLE_GROQ_MODELS.index(
                             os.getenv("GROQ_MODEL", rag.DEFAULT_GROQ_MODEL))
                         if os.getenv("GROQ_MODEL", rag.DEFAULT_GROQ_MODEL) in rag.AVAILABLE_GROQ_MODELS else 0)
    threshold = st.slider("Minimum similarity", 0.0, 0.9, float(engine.min_similarity), 0.01,
                          help="If the best match scores below this, the bot answers that the "
                               "information is not in the dataset without calling the LLM.")
    show_sources = st.toggle("Show retrieved sources", value=True)
    st.caption(f"Top-k records retrieved: **{rag.TOP_K}**")

    st.divider()
    st.subheader("💡 Try a question")
    for q in SAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True, key=f"sample_{q}"):
            st.session_state.pending = q

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(f"📄 {engine.num_records} records indexed")
    st.caption("🔑 Groq API key: " + ("✅ found" if api_key_present else "❌ missing (see README)"))

engine.min_similarity = threshold

# --------------------------------------------------------------------------- #
# Main page
# --------------------------------------------------------------------------- #
st.markdown(
    '<div class="hero"><h1>🎓 College FAQ Chatbot</h1>'
    "<p>Ask about admissions, fees, hostels, library, exams and more. "
    "Answers come only from the FAQ dataset.</p></div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="demo-note"><b>Demonstration data.</b> The FAQ records are fictional sample '
    "content for a college assignment. They are <b>not</b> verified information from any real college.</div>",
    unsafe_allow_html=True,
)
if not api_key_present:
    st.warning("No `GROQ_API_KEY` found. Add it to a `.env` file (copy `.env.example`) and restart. "
               "Out-of-dataset questions can still be refused, but real answers need the key.")

if not st.session_state.messages:
    st.info("👋 Hi! Pick a sample question in the sidebar or type your own below.")

for m in st.session_state.messages:
    render_message(m, threshold, show_sources)

# --------------------------------------------------------------------------- #
# Handle a new question
# --------------------------------------------------------------------------- #
typed = st.chat_input("Ask a question about the college...", max_chars=rag.MAX_QUESTION_CHARS)
question = st.session_state.pending or typed
st.session_state.pending = None

if question:
    try:
        question = rag.validate_question(question)   # input validation
    except rag.InvalidQuestionError as exc:
        st.warning(str(exc))
        question = None

if question:
    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    render_message(user_msg, threshold, show_sources)

    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Searching the dataset..."):
            try:
                try:
                    engine.set_llm(get_llm(model))
                except rag.MissingAPIKeyError:
                    engine.set_llm(None)      # refusals still work; real answers will raise below
                resp = engine.answer(question)
                reply = {"role": "assistant", "content": resp.answer,
                         "sources": resp.sources, "grounded": resp.grounded}
            except rag.RAGError as exc:
                reply = {"role": "assistant", "content": f"⚠️ {exc}", "error": True}
            except Exception as exc:
                reply = {"role": "assistant", "content": f"⚠️ Something went wrong: {exc}", "error": True}
    st.session_state.messages.append(reply)
    # Re-render the finished reply in place of the spinner container.
    st.rerun()
