"""Smoke tests for the Streamlit pages (AppTest, offline providers)."""

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = Path(__file__).resolve().parents[1] / "app"


@pytest.fixture()
def app_env(indexed_dir, monkeypatch):
    from mortgage_rag.config import reset_settings_cache

    for k, v in indexed_dir.model_dump().items():
        if v is not None:
            monkeypatch.setenv(k.upper(), str(v))
    reset_settings_cache()
    yield
    reset_settings_cache()


def _home():
    import streamlit as st

    st.cache_resource.clear()  # each test gets a service built from its own environment
    at = st_testing.AppTest.from_file(str(APP / "Home.py"), default_timeout=120)
    at.run()
    assert not at.exception
    return at


def _ask_button(at):
    return next(b for b in at.button if b.label == "Ask")


def test_home_ask_and_feedback(app_env):
    at = _home()
    at.text_input[0].input("What is the prepayment penalty clause in the loan agreement for LF-1002?")
    _ask_button(at).click().run()
    assert not at.exception
    assert any("prepayment penalty" in s.value for s in at.success)
    at.button(key=next(b.key for b in at.button if b.key and b.key.startswith("down-"))).click().run()
    assert not at.exception


def test_home_empty_question_explains_instead_of_doing_nothing(app_env):
    at = _home()
    _ask_button(at).click().run()
    assert not at.exception
    assert any("Type a question first" in w.value for w in at.warning)
    assert not at.success


def test_home_example_button_answers(app_env):
    at = _home()
    at.button(key="example-1").click().run()
    assert not at.exception
    assert any("balloon payment" in s.value for s in at.success)
    at.button(key="example-3").click().run()  # HOA fee is not in the documents -> refusal
    assert any("couldn't find sufficient evidence" in w.value for w in at.warning)


def test_home_empty_index_shows_instructions(app_env, tmp_path, monkeypatch):
    from mortgage_rag.config import reset_settings_cache

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "empty"))
    reset_settings_cache()
    at = _home()
    assert any("No indexed documents" in w.value for w in at.warning)


def test_home_provider_failure_shows_error(app_env, monkeypatch):
    from mortgage_rag.config import reset_settings_cache

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setitem(__import__("sys").modules, "langchain_openai", None)  # simulate package not installed
    reset_settings_cache()
    import streamlit as st

    st.cache_resource.clear()
    at = st_testing.AppTest.from_file(str(APP / "Home.py"), default_timeout=120)
    at.run()
    assert any("could not start" in e.value for e in at.error)


@pytest.mark.parametrize("page", ["1_Use_Cases.py", "2_Ingest.py", "3_Review_Queue.py", "4_Admin.py"])
def test_pages_render(app_env, page):
    at = st_testing.AppTest.from_file(str(APP / "pages" / page), default_timeout=120)
    at.run()
    assert not at.exception


def test_home_upload_scope_sticks_across_questions(app_env):
    at = _home()
    at.session_state["pending_scope"] = ["LF-1006"]  # what a successful upload sets
    at.run()
    assert any("Asking about **LF-1006**" in i.value for i in at.info)
    for q in ("Is there a balloon payment?", "What is the interest rate?"):
        at.text_input[0].input(q)
        _ask_button(at).click().run()
        assert not at.exception
        assert at.session_state["scope_files"] == ["LF-1006"]  # still scoped after each question
    assert all(c.filename.startswith("LF-1006") for h in at.session_state["history"] for c in h.citations)
    assert len(at.session_state["history"]) == 2 and any(s.value == "Earlier questions" for s in at.subheader)
    next(b for b in at.button if b.label == "Search all documents").click().run()
    assert not at.exception
    assert at.session_state["scope_files"] == []
    assert not any("Asking about" in i.value for i in at.info)
