"""The web UI starts, reads a preset, and lets you build only when it can."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from forge.llm import OllamaBackend  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")


def _build_button(app):
    return next(b for b in app.button if b.label == "Build agent")


def test_build_page(monkeypatch, tmp_path):
    import streamlit as st
    monkeypatch.setattr(OllamaBackend, "problem", lambda self: None)
    st.cache_data.clear()
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception and _build_button(app).disabled
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("Leave is 24 days.", encoding="utf-8")
    app.text_area(key="brief").set_value("An HR assistant")
    app.text_input(key="docs").set_value(f'"{docs}"').run()  # quoted, as Explorer copies it
    assert not app.exception and not _build_button(app).disabled
    app.text_input(key="docs").set_value(str(tmp_path / "missing")).run()
    assert app.error and _build_button(app).disabled
    st.cache_data.clear()
