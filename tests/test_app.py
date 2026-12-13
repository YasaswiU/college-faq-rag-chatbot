"""UI smoke tests using Streamlit's AppTest (offline: fake embedder + fake LLM)."""
import pytest
from streamlit.testing.v1 import AppTest

import rag_engine as rag
from tests.conftest import FakeLLM, HashingEmbedder

APP = str(rag.PROJECT_ROOT / "app.py")


@pytest.fixture()
def app(monkeypatch):
    import streamlit as st
    st.cache_resource.clear()
    df = rag.load_dataset(rag.DEFAULT_DATASET_PATH)
    monkeypatch.setattr(rag, "build_engine",
                        lambda *a, **k: rag.RAGEngine(df, HashingEmbedder(), min_similarity=0.2))
    monkeypatch.setattr(rag, "create_llm", lambda model=None: FakeLLM("The library opens at 8 AM."))
    monkeypatch.setattr(rag, "load_env", lambda: None)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake")
    return AppTest.from_file(APP, default_timeout=30)


def texts(at):
    # at.markdown lists every st.markdown call on the page (works across Streamlit versions)
    return [m.value for m in at.markdown]


def test_app_loads_without_exception(app):
    at = app.run()
    assert not at.exception
    assert any("Demonstration data" in m.value for m in at.markdown)


def test_grounded_question_shows_answer_and_history(app):
    at = app.run()
    at.chat_input[0].set_value("What are the library timings?").run()
    assert not at.exception
    assert "The library opens at 8 AM." in texts(at)
    at.chat_input[0].set_value("What is the hostel fee?").run()
    assert len(at.chat_message) == 4          # history is kept across turns
    assert any("similarity" in m.value for m in at.markdown)  # scores rendered


def test_out_of_dataset_question_is_refused(app):
    at = app.run()
    at.chat_input[0].set_value("What is the capital of France?").run()
    assert rag.NOT_FOUND_MESSAGE in texts(at)


def test_invalid_input_shows_warning(app):
    at = app.run()
    at.chat_input[0].set_value("ab").run()
    assert any("too short" in w.value for w in at.warning)
    assert len(at.chat_message) == 0


def test_missing_api_key_shows_friendly_error(app, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(rag, "create_llm", lambda model=None: rag.GroqLLM(model=model or rag.DEFAULT_GROQ_MODEL))
    at = app.run()
    assert any("GROQ_API_KEY" in w.value for w in at.warning)
    at.chat_input[0].set_value("What are the library timings?").run()
    assert not at.exception
    assert any("GROQ_API_KEY" in t for t in texts(at))


def test_clear_conversation(app):
    at = app.run()
    at.chat_input[0].set_value("What are the library timings?").run()
    next(b for b in at.sidebar.button if "Clear" in b.label).click().run()
    assert len(at.chat_message) == 0


def test_startup_error_is_shown_not_crashed(app, monkeypatch):
    def broken(*a, **k):
        raise rag.DatasetError("Dataset file not found: x.csv")
    monkeypatch.setattr(rag, "build_engine", broken)
    at = app.run()
    assert not at.exception
    assert any("Dataset file not found" in e.value for e in at.error)
