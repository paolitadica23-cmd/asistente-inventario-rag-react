"""Pruebas sin conexión a la API: usan un modelo simulado (FakeLLM) para verificar la lógica.

Ejecutar:  python -m pytest -q
"""
import re
import unicodedata

import numpy as np
import pytest
from sklearn.feature_extraction.text import HashingVectorizer

from rag_core import (Asistente, Memoria, PasoReAct, cargar_chunks,
                      clasificar_riesgo, tabla_inventario)

_hv = HashingVectorizer(n_features=768, norm="l2", alternate_sign=False, analyzer="char_wb", ngram_range=(3, 5))


def _nz(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")


class FakeLLM:
    """Embeddings por hashing y un agente guionado: no llama a ninguna API."""

    def embed(self, textos, tipo):
        return _hv.transform([_nz(t) for t in textos]).toarray().astype("float32")

    def texto(self, prompt, temperatura=0.0):
        frag = re.findall(r"\[fragmento (\d+)\]", prompt)
        return f"(simulado) fuente: fragmento {frag[0] if frag else '-'}"

    def json(self, prompt, esquema):
        n = len(re.findall(r"^Paso \d+:", prompt, flags=re.M))
        q = re.search(r"PREGUNTA ACTUAL: (.*)", prompt).group(1)
        if "Cartagena" in q:
            return esquema(pensamiento="Fuera de tema", accion="responder", entrada="No puedo ayudar con eso.")
        if "inventada" in q:
            return esquema(pensamiento="Pruebo una herramienta inexistente", accion="hackear", entrada="x") if n == 0 else \
                esquema(pensamiento="Respondo", accion="responder", entrada="Listo")
        pasos = [("consultar_inventario", "Amoxicilina"), ("calcular_riesgo", "Amoxicilina"),
                 ("buscar_politica", "acciones para riesgo ALTO descuento devolución retiro")]
        if n < 3:
            a, e = pasos[n]
            return esquema(pensamiento=f"paso {n + 1}", accion=a, entrada=e)
        return esquema(pensamiento="ya tengo todo", accion="responder", entrada="Riesgo ALTO; descuento de hasta 30 %.")


@pytest.fixture(scope="module")
def asistente():
    return Asistente(FakeLLM())


def test_clasificacion_riesgo_de_los_10_productos(asistente):
    esperado = ["BAJO", "ALTO", "MEDIO", "ALTO", "BAJO", "ALTO", "MEDIO", "BAJO", "MEDIO", "ALTO"]
    assert list(tabla_inventario(asistente.inventario)["riesgo"]) == esperado


@pytest.mark.parametrize("dias,cobertura,nivel", [
    (30, 1, "ALTO"), (31, 1, "MEDIO"), (90, 1, "MEDIO"), (91, 1, "BAJO"),
    (100, 70, "MEDIO"), (100, 69, "BAJO"), (100, 101, "ALTO")])
def test_bordes_de_las_reglas(dias, cobertura, nivel):
    assert clasificar_riesgo(dias, cobertura) == nivel


def test_chunking_deja_completo_el_parrafo_de_riesgo_alto():
    chunks = cargar_chunks()
    assert len(chunks) == 12
    alto = [c for c in chunks if "Riesgo ALTO. Se autoriza" in c["texto"]]
    assert len(alto) == 1
    assert "30 %" in alto[0]["texto"] and "15 días o menos" in alto[0]["texto"]


def test_recuperacion_trae_el_trozo_de_merma(asistente):
    textos = " ".join(c["texto"] for _, c in asistente.buscar("meta de merma por vencimiento"))
    assert "1,5 %" in textos


def test_herramientas(asistente):
    assert "Stock: 180" in asistente.tool_consultar_inventario("amoxicilina")
    assert "NIVEL DE RIESGO = ALTO" in asistente.tool_calcular_riesgo("Amoxicilina")
    assert "No encontré" in asistente.tool_calcular_riesgo("Producto Inexistente XYZ")
    with pytest.raises(Exception):
        asistente.tool_buscar_politica("a")  # Pydantic rechaza entradas muy cortas


def test_agente_hace_el_ciclo_completo_y_guarda_memoria(asistente):
    mem = Memoria()
    res = asistente.agente("¿Riesgo de la Amoxicilina?", mem)
    assert [p["accion"] for p in res.pasos] == ["consultar_inventario", "calcular_riesgo", "buscar_politica", "responder"]
    assert "ALTO" in res.respuesta and len(mem.turnos) == 1


def test_agente_fuera_de_tema_responde_en_un_paso(asistente):
    res = asistente.agente("¿Cuánto cuesta un viaje a Cartagena?", Memoria())
    assert len(res.pasos) == 1 and "No puedo" in res.respuesta


def test_herramienta_inexistente_no_rompe_el_agente(asistente):
    res = asistente.agente("pregunta inventada", Memoria())
    assert "no existe" in res.pasos[0]["observacion"] and res.respuesta == "Listo"


def test_memoria_guarda_solo_los_ultimos_4_turnos():
    m = Memoria(max_turnos=4)
    for i in range(6):
        m.agregar(f"p{i}", f"r{i}")
    assert len(m.turnos) == 4 and m.turnos[0][0] == "p2"
