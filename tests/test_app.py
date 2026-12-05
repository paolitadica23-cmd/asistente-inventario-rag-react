"""Prueba de humo de la interfaz Streamlit con el modelo simulado (sin API)."""
from pathlib import Path

import rag_core
from streamlit.testing.v1 import AppTest

from tests.test_core import FakeLLM

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _app(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "clave-falsa")
    monkeypatch.setattr(rag_core, "GeminiClient", lambda clave: FakeLLM())
    return AppTest.from_file(APP, default_timeout=60)


def test_la_app_arranca_y_muestra_las_pestanas(monkeypatch):
    at = _app(monkeypatch).run()
    assert not at.exception
    assert len(at.tabs) == 4


def test_el_agente_responde_en_el_chat(monkeypatch):
    at = _app(monkeypatch).run()
    at.chat_input[0].set_value("¿Riesgo de la Amoxicilina?").run()
    assert not at.exception
    textos = [m.markdown[0].value for m in at.chat_message if m.markdown]
    assert any("ALTO" in t for t in textos)


def test_sin_clave_muestra_un_error_claro(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert any("Falta la clave" in e.value for e in at.error)
