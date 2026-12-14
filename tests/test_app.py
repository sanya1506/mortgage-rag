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


def test_home_ask_and_feedback(app_env):
    at = st_testing.AppTest.from_file(str(APP / "Home.py"), default_timeout=120)
    at.run()
    at.text_input[0].input("What is the prepayment penalty clause in the loan agreement for LF-1002?")
    at.button[0].click().run()
    assert not at.exception
    assert any("prepayment penalty" in s.value for s in at.success)
    at.button(key=next(b.key for b in at.button if b.key and b.key.startswith("down-"))).click().run()
    assert not at.exception


@pytest.mark.parametrize("page", ["1_Use_Cases.py", "2_Ingest.py", "3_Review_Queue.py", "4_Admin.py"])
def test_pages_render(app_env, page):
    at = st_testing.AppTest.from_file(str(APP / "pages" / page), default_timeout=120)
    at.run()
    assert not at.exception
