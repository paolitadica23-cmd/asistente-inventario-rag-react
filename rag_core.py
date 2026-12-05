"""Núcleo del asistente de inventario: RAG (recuperación + prompt grounded) y agente ReAct.

Este módulo no depende de Streamlit: lo usan la app (app.py), el script de evaluación
(evaluar.py) y las pruebas (tests/). El modelo de lenguaje se inyecta (clase GeminiClient),
así se puede probar todo el flujo sin gastar llamadas a la API.
"""
from __future__ import annotations

import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field, ValidationError
from pypdf import PdfReader

BASE = Path(__file__).parent
PDF_PATH = BASE / "data" / "Politica_Inventario_Riesgo_Vencimiento.pdf"
CSV_PATH = BASE / "data" / "inventario_demo.csv"

MODELO_LLM = os.environ.get("MODELO_LLM", "gemini-3.5-flash-lite")
MODELO_EMB = os.environ.get("MODELO_EMB", "gemini-embedding-001")
DIM_EMB = 768
K_FRAGMENTOS = 4
MAX_PASOS = 6


# --------------------------------------------------------------------------------------
# Conexión con Gemini
# --------------------------------------------------------------------------------------
def _con_reintento(fn, intentos: int = 4):
    """Reintenta si el plan gratuito pide esperar (429) o el servicio está ocupado (503)."""
    for i in range(intentos):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            reintentable = any(c in msg for c in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))
            if i < intentos - 1 and reintentable:
                time.sleep(8 * (i + 1))
            else:
                raise


class GeminiClient:
    """Tres operaciones: texto libre, JSON validado con Pydantic y embeddings."""

    def __init__(self, api_key: str, modelo_llm: str = MODELO_LLM, modelo_emb: str = MODELO_EMB):
        from google import genai
        from google.genai import types

        self._types = types
        self.client = genai.Client(api_key=api_key)
        self.modelo_llm = modelo_llm
        self.modelo_emb = modelo_emb

    def texto(self, prompt: str, temperatura: float = 0.0) -> str:
        t = self._types
        r = _con_reintento(lambda: self.client.models.generate_content(
            model=self.modelo_llm, contents=prompt,
            config=t.GenerateContentConfig(temperature=temperatura)))
        return r.text.strip()

    def json(self, prompt: str, esquema: type[BaseModel]):
        t = self._types
        r = _con_reintento(lambda: self.client.models.generate_content(
            model=self.modelo_llm, contents=prompt,
            config=t.GenerateContentConfig(
                temperature=0.0, response_mime_type="application/json", response_schema=esquema)))
        return esquema.model_validate_json(r.text)

    def embed(self, textos: list[str], tipo: str) -> np.ndarray:
        """tipo: RETRIEVAL_DOCUMENT (trozos del PDF) o RETRIEVAL_QUERY (la pregunta)."""
        t = self._types
        vecs: list[list[float]] = []
        for i in range(0, len(textos), 50):
            lote = textos[i:i + 50]
            r = _con_reintento(lambda: self.client.models.embed_content(
                model=self.modelo_emb, contents=lote,
                config=t.EmbedContentConfig(task_type=tipo, output_dimensionality=DIM_EMB)))
            vecs += [e.values for e in r.embeddings]
        arr = np.array(vecs, dtype="float32")
        faiss.normalize_L2(arr)  # con vectores normalizados, producto punto = similitud coseno
        return arr


# --------------------------------------------------------------------------------------
# RAG: carga, chunking, índice vectorial
# --------------------------------------------------------------------------------------
def _limpiar(texto: str) -> str:
    """El PDF parte los renglones por el ancho de la página: se unen para que cada párrafo
    (por ejemplo, las acciones de riesgo ALTO) quede completo en un solo trozo."""
    texto = re.sub(r"(?<![.:?])\n", " ", texto)
    return re.sub(r"\n", "\n\n", texto)


def cargar_chunks(pdf_path: Path = PDF_PATH, chunk_size: int = 400, overlap: int = 80) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap, separators=["\n\n", "\n", ". ", " "])
    chunks: list[dict] = []
    for n_pag, pagina in enumerate(PdfReader(str(pdf_path)).pages, start=1):
        for trozo in splitter.split_text(_limpiar(pagina.extract_text())):
            chunks.append({"id": len(chunks) + 1, "pagina": n_pag, "texto": trozo})
    return chunks


PROMPT_GROUNDED = """Eres un asistente de la Droguería Modelo. Responde la pregunta usando ÚNICAMENTE
los fragmentos del documento que aparecen abajo.

Reglas:
1. Si la respuesta no está en los fragmentos, responde exactamente: "No encuentro esa información en la política de inventario."
2. No uses conocimiento externo ni inventes cifras.
3. Responde en español, claro y breve, y al final cita los fragmentos usados así: (fuente: fragmento N).

FRAGMENTOS:
{contexto}

PREGUNTA: {pregunta}
RESPUESTA:"""


# --------------------------------------------------------------------------------------
# Reglas de negocio (sección 3 de la política) y herramientas del agente
# --------------------------------------------------------------------------------------
def clasificar_riesgo(dias_para_vencer: float, cobertura: float) -> str:
    """ALTO: vence en <=30 días o la cobertura supera los días para vencer.
    MEDIO: faltan 31-90 días o la cobertura es >=70 % de los días para vencer. BAJO: el resto."""
    if dias_para_vencer <= 30 or cobertura > dias_para_vencer:
        return "ALTO"
    if 31 <= dias_para_vencer <= 90 or cobertura >= 0.7 * dias_para_vencer:
        return "MEDIO"
    return "BAJO"


def tabla_inventario(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega cobertura (días) y nivel de riesgo a cada producto del inventario."""
    out = df.copy()
    out["cobertura_dias"] = (out["stock"] / out["ventas_diarias"]).round(1)
    out["riesgo"] = [clasificar_riesgo(d, c) for d, c in zip(out["dias_para_vencer"], out["cobertura_dias"])]
    return out


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFD", str(t).lower())
    return "".join(ch for ch in t if unicodedata.category(ch) != "Mn")


class ArgsBuscarPolitica(BaseModel):
    consulta: str = Field(min_length=3, max_length=300)


class ArgsProducto(BaseModel):
    producto: str = Field(min_length=3, max_length=100)


class PasoReAct(BaseModel):
    pensamiento: str = Field(description="Razonamiento breve de por qué se da este paso")
    accion: str = Field(description="Una de: buscar_politica, consultar_inventario, calcular_riesgo, responder")
    entrada: str = Field(description="Texto de entrada para la herramienta, o la respuesta final si la acción es responder")


class Memoria:
    """Memoria conversacional: guarda los últimos turnos para entender 'ese producto'."""

    def __init__(self, max_turnos: int = 4):
        self.turnos: list[tuple[str, str]] = []
        self.max_turnos = max_turnos

    def agregar(self, pregunta: str, respuesta: str) -> None:
        self.turnos = (self.turnos + [(pregunta, respuesta)])[-self.max_turnos:]

    def texto(self) -> str:
        if not self.turnos:
            return "(sin conversación previa)"
        return "\n".join(f"Usuario: {p}\nAsistente: {r}" for p, r in self.turnos)

    def limpiar(self) -> None:
        self.turnos = []


SISTEMA_REACT = """Eres un asistente de inventario de la Droguería Modelo. Resuelves la pregunta paso a paso con el ciclo
ReAct: Pensamiento -> Acción -> Observación.

HERRAMIENTAS (elige UNA por paso):
- buscar_politica: busca en la política de inventario (entrada: consulta en español).
- consultar_inventario: devuelve stock, ventas diarias y días para vencer (entrada: nombre del producto).
- calcular_riesgo: calcula cobertura y nivel de riesgo BAJO/MEDIO/ALTO (entrada: nombre del producto).
- responder: entrega la respuesta final al usuario (entrada: el texto de la respuesta).

REGLAS:
1. Usa SOLO la información de las observaciones. No inventes cifras ni reglas.
2. Si una herramienta no encuentra algo, dilo con honestidad en la respuesta final.
3. Para saber qué hacer con un producto: primero calcula su riesgo y luego busca en la política las acciones de ese nivel.
4. Cuando tengas lo necesario, usa 'responder' con una respuesta clara y breve en español.
5. Si la pregunta no tiene que ver con inventario ni con la política, usa 'responder' diciendo que no puedes ayudar con eso.
6. Al usar buscar_politica para saber qué hacer, escribe una consulta completa con el nivel y las acciones, por ejemplo: 'acciones para riesgo ALTO descuento devolución retiro'.
7. Usa solo las acciones del nivel de riesgo que corresponde (ALTO, MEDIO o BAJO). Nunca mezcles acciones de otro nivel."""


@dataclass
class ResultadoAgente:
    respuesta: str
    pasos: list[dict] = field(default_factory=list)  # pensamiento, accion, entrada, observacion


# --------------------------------------------------------------------------------------
# Asistente: une el RAG y el agente
# --------------------------------------------------------------------------------------
class Asistente:
    def __init__(self, llm, pdf_path: Path = PDF_PATH, csv_path: Path = CSV_PATH):
        self.llm = llm
        self.chunks = cargar_chunks(pdf_path)
        vectores = llm.embed([c["texto"] for c in self.chunks], "RETRIEVAL_DOCUMENT")
        self.indice = faiss.IndexFlatIP(vectores.shape[1])
        self.indice.add(vectores)
        self.inventario = pd.read_csv(csv_path)

    # ---- RAG ----
    def buscar(self, pregunta: str, k: int = K_FRAGMENTOS) -> list[tuple[float, dict]]:
        q = self.llm.embed([pregunta], "RETRIEVAL_QUERY")
        puntajes, pos = self.indice.search(q, k)
        return [(float(p), self.chunks[i]) for p, i in zip(puntajes[0], pos[0])]

    def responder_rag(self, pregunta: str, k: int = K_FRAGMENTOS) -> tuple[str, list[tuple[float, dict]]]:
        encontrados = self.buscar(pregunta, k)
        contexto = "\n\n".join(f"[fragmento {c['id']}] {c['texto']}" for _, c in encontrados)
        respuesta = self.llm.texto(PROMPT_GROUNDED.format(contexto=contexto, pregunta=pregunta))
        return respuesta, encontrados

    # ---- Herramientas ----
    def _fila_producto(self, nombre: str):
        q = _norm(nombre)
        palabras = [w for w in re.findall(r"\w+", q) if len(w) >= 4]
        mejor, mejor_pts = None, 0
        for _, fila in self.inventario.iterrows():
            nombre_f = _norm(fila["producto"])
            pts = (10 if q in nombre_f else 0) + sum(1 for w in palabras if w in nombre_f)
            if pts > mejor_pts:
                mejor, mejor_pts = fila, pts
        return mejor

    def tool_buscar_politica(self, consulta: str) -> str:
        args = ArgsBuscarPolitica(consulta=consulta)
        return "\n".join(f"[fragmento {c['id']}] {c['texto']}" for _, c in self.buscar(args.consulta))

    def tool_consultar_inventario(self, producto: str) -> str:
        args = ArgsProducto(producto=producto)
        f = self._fila_producto(args.producto)
        if f is None:
            return f"No encontré el producto '{args.producto}' en el inventario."
        return (f"Producto: {f['producto']} | Stock: {int(f['stock'])} unidades | "
                f"Ventas diarias: {f['ventas_diarias']} | Días para vencer: {int(f['dias_para_vencer'])} | "
                f"Cadena de frío: {f['cadena_frio']}")

    def tool_calcular_riesgo(self, producto: str) -> str:
        args = ArgsProducto(producto=producto)
        f = self._fila_producto(args.producto)
        if f is None:
            return f"No encontré el producto '{args.producto}' en el inventario."
        cobertura = f["stock"] / f["ventas_diarias"]
        nivel = clasificar_riesgo(f["dias_para_vencer"], cobertura)
        return (f"{f['producto']}: cobertura = {cobertura:.1f} días; faltan {int(f['dias_para_vencer'])} días para vencer; "
                f"NIVEL DE RIESGO = {nivel}.")

    @property
    def herramientas(self) -> dict:
        return {
            "buscar_politica": self.tool_buscar_politica,
            "consultar_inventario": self.tool_consultar_inventario,
            "calcular_riesgo": self.tool_calcular_riesgo,
        }

    # ---- Agente ReAct ----
    def agente(self, pregunta: str, memoria: Memoria, max_pasos: int = MAX_PASOS) -> ResultadoAgente:
        bitacora = ""
        pasos: list[dict] = []
        for n in range(1, max_pasos + 1):
            prompt = (f"{SISTEMA_REACT}\n\nCONVERSACIÓN PREVIA:\n{memoria.texto()}\n\n"
                      f"PREGUNTA ACTUAL: {pregunta}\n\nPASOS HECHOS HASTA AHORA:\n{bitacora or '(ninguno)'}\n\n"
                      f"Decide el siguiente paso.")
            try:
                decision = self.llm.json(prompt, PasoReAct)
            except ValidationError:
                bitacora += "\n[Error de formato; intenta de nuevo con el JSON pedido]"
                continue
            accion = decision.accion.strip()
            if accion == "responder":
                pasos.append({"paso": n, "pensamiento": decision.pensamiento, "accion": accion,
                              "entrada": "(respuesta final)", "observacion": ""})
                memoria.agregar(pregunta, decision.entrada)
                return ResultadoAgente(decision.entrada, pasos)
            herramienta = self.herramientas.get(accion)
            if herramienta is None:
                observacion = f"Herramienta '{accion}' no existe. Usa una de: {list(self.herramientas)} o responder."
            else:
                try:
                    observacion = herramienta(decision.entrada)
                except ValidationError:
                    observacion = "La entrada no es válida (muy corta, muy larga o vacía)."
            pasos.append({"paso": n, "pensamiento": decision.pensamiento, "accion": accion,
                          "entrada": decision.entrada, "observacion": observacion})
            bitacora += (f"\nPaso {n}: Pensamiento: {decision.pensamiento}\n  Acción: {accion}({decision.entrada})"
                         f"\n  Observación: {observacion}")
        respuesta = "No pude completar la tarea en el máximo de pasos permitido."
        memoria.agregar(pregunta, respuesta)
        return ResultadoAgente(respuesta, pasos)
