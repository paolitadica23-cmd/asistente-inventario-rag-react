"""App web (Streamlit): asistente de inventario con RAG y agente ReAct.

Ejecutar en local:  streamlit run app.py
La clave de Gemini se lee de st.secrets["GEMINI_API_KEY"] o de la variable de entorno GEMINI_API_KEY.
Nunca se escribe en el código ni se sube a GitHub.
"""
import os

import streamlit as st

from rag_core import (CSV_PATH, MAX_PASOS, Asistente, GeminiClient, Memoria,
                      tabla_inventario)

st.set_page_config(page_title="Asistente de inventario · RAG + ReAct", page_icon="💊", layout="wide")

EJEMPLOS = [
    "¿Cuál es el nivel de riesgo de la Amoxicilina y qué dice la política que debo hacer con ella?",
    "Y si a ese producto le quedaran solo 12 días para vencer, ¿qué haría la política?",
    "¿Qué producto tiene el riesgo más urgente? Revisa el Ibuprofeno.",
    "¿Cuántos días de vacaciones tienen los empleados?",
]
EJEMPLOS_RAG = [
    "¿Qué descuento máximo se autoriza cuando el riesgo es ALTO y quién lo aprueba?",
    "¿Entre qué temperaturas se almacenan los productos de cadena de frío?",
    "¿Cuál es la meta institucional de merma por vencimiento?",
]
LIMITE_PREGUNTA = 400
ICONOS = {"buscar_politica": "📄", "consultar_inventario": "📦", "calcular_riesgo": "⚖️", "responder": "✅"}


def obtener_clave() -> str | None:
    try:
        clave = st.secrets.get("GEMINI_API_KEY")
    except Exception:  # no hay archivo de secretos
        clave = None
    return clave or os.environ.get("GEMINI_API_KEY")


@st.cache_resource(show_spinner="Preparando el documento: chunking, embeddings y base vectorial FAISS…")
def cargar_asistente(clave: str) -> Asistente:
    return Asistente(GeminiClient(clave))


# ---------------------------------------------------------------- Estilos y encabezado
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg, #0f766e 0%, #0e7490 55%, #1d4ed8 100%);
       border-radius: 18px; padding: 28px 32px; margin-bottom: 18px; color: #fff;}
.hero h1 {color: #fff; font-size: 2rem; margin: 0 0 6px 0; padding: 0; line-height: 1.2;}
.hero p {color: #e0f2fe; margin: 0; font-size: 1rem;}
.chips {margin-top: 14px;}
.chip {display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
       border-radius: 999px; padding: 3px 12px; margin: 0 6px 6px 0; font-size: .82rem; color: #fff;}
div[data-testid="stMetric"] {background: rgba(148,163,184,.12); border: 1px solid rgba(148,163,184,.3);
       border-radius: 14px; padding: 14px 18px;}
div[data-testid="stMetricValue"] {font-size: 2.2rem;}
button[data-baseweb="tab"] {font-size: 1rem; font-weight: 600;}
section[data-testid="stSidebar"] .stButton button {text-align: left; font-size: .85rem; border-radius: 12px;}
.paso {border-left: 4px solid #0e7490; padding: 4px 0 4px 12px; margin: 10px 0 4px 0; font-weight: 600;}
</style>
<div class="hero">
  <h1>💊 Asistente de inventario</h1>
  <p>Pregunta en lenguaje natural qué hacer con los productos próximos a vencer. Lee la política, consulta el inventario y razona paso a paso.</p>
  <div class="chips"><span class="chip">RAG</span><span class="chip">Agente ReAct</span>
  <span class="chip">Gemini</span><span class="chip">FAISS</span><span class="chip">Streamlit</span></div>
</div>
""", unsafe_allow_html=True)

clave = obtener_clave()
if not clave:
    st.error("Falta la clave de Gemini. Configúrala como secreto `GEMINI_API_KEY` "
             "(Streamlit Cloud → Settings → Secrets) o como variable de entorno. Ver el README.")
    st.stop()

try:
    asistente = cargar_asistente(clave)
except Exception as e:  # noqa: BLE001
    st.error(f"No se pudo preparar el documento: {e}")
    st.stop()

if "memoria" not in st.session_state:
    st.session_state.memoria = Memoria()
    st.session_state.mensajes = []
    st.session_state.pendiente = None

# ---------------------------------------------------------------- Barra lateral
with st.sidebar:
    st.header("Cómo usarlo")
    st.markdown("**Agente:** piensa, elige una herramienta y mira el resultado (ciclo ReAct, "
                f"máx. {MAX_PASOS} pasos).\n\n**RAG:** responde solo con fragmentos del PDF y cita la fuente.")
    st.subheader("Preguntas de ejemplo")
    for i, ej in enumerate(EJEMPLOS):
        if st.button(ej, key=f"ej{i}", use_container_width=True):
            st.session_state.pendiente = ej
    if st.button("🧹 Limpiar conversación", use_container_width=True):
        st.session_state.memoria.limpiar()
        st.session_state.mensajes = []
        st.rerun()
    st.warning("Tus preguntas se envían a la API de Google Gemini. **No escribas datos personales.**")

tab_agente, tab_rag, tab_inv, tab_info = st.tabs(
    ["💬 Agente", "📄 Consulta a la política (RAG)", "📦 Inventario y riesgo", "ℹ️ Cómo funciona, sesgo y ley"])

# ---------------------------------------------------------------- Pestaña: agente
with tab_agente:
    for m in st.session_state.mensajes:
        with st.chat_message(m["rol"]):
            st.markdown(m["texto"])
            if m.get("pasos"):
                with st.expander(f"Ver los {len(m['pasos'])} pasos del agente"):
                    for p in m["pasos"]:
                        st.markdown(f"<div class='paso'>Paso {p['paso']} · {ICONOS.get(p['accion'], '▪️')} {p['accion']}</div>", unsafe_allow_html=True)
                        st.caption(f"Pensamiento: {p['pensamiento']}")
                        if p["observacion"]:
                            st.code(p["observacion"], language="text")

    pregunta = st.chat_input("Pregunta sobre un producto o sobre la política…", max_chars=LIMITE_PREGUNTA)
    if st.session_state.pendiente:
        pregunta, st.session_state.pendiente = st.session_state.pendiente, None

    if pregunta:
        st.session_state.mensajes.append({"rol": "user", "texto": pregunta})
        with st.chat_message("user"):
            st.markdown(pregunta)
        with st.chat_message("assistant"):
            with st.spinner("El agente está razonando…"):
                try:
                    res = asistente.agente(pregunta, st.session_state.memoria)
                    texto, pasos = res.respuesta, res.pasos
                except Exception as e:  # noqa: BLE001
                    texto, pasos = f"⚠️ No pude responder ahora ({type(e).__name__}). Intenta de nuevo en unos segundos.", []
            st.markdown(texto)
            if pasos:
                with st.expander(f"Ver los {len(pasos)} pasos del agente", expanded=True):
                    for p in pasos:
                        st.markdown(f"<div class='paso'>Paso {p['paso']} · {ICONOS.get(p['accion'], '▪️')} {p['accion']}</div>", unsafe_allow_html=True)
                        st.caption(f"Pensamiento: {p['pensamiento']}")
                        if p["observacion"]:
                            st.code(p["observacion"], language="text")
        st.session_state.mensajes.append({"rol": "assistant", "texto": texto, "pasos": pasos})

# ---------------------------------------------------------------- Pestaña: RAG
with tab_rag:
    st.markdown("Respuesta **solo con el PDF** (sin herramientas). Si la información no está, "
                "el sistema responde que no la encuentra.")
    ej_rag = st.selectbox("Pregunta de ejemplo (opcional)", [""] + EJEMPLOS_RAG)
    preg_rag = st.text_input("Tu pregunta", value=ej_rag, max_chars=LIMITE_PREGUNTA)
    if st.button("Consultar", type="primary") and preg_rag.strip():
        with st.spinner("Buscando en el documento…"):
            try:
                resp, encontrados = asistente.responder_rag(preg_rag.strip())
                st.success(resp)
                with st.expander("Fragmentos recuperados (con similitud)"):
                    for p, c in encontrados:
                        st.markdown(f"**Fragmento {c['id']}** · pág. {c['pagina']} · similitud {p:.3f}")
                        st.write(c["texto"])
            except Exception as e:  # noqa: BLE001
                st.error(f"No pude responder ahora ({type(e).__name__}). Intenta de nuevo.")

# ---------------------------------------------------------------- Pestaña: inventario
with tab_inv:
    st.markdown("Inventario de demostración (10 productos). El riesgo se calcula con código, "
                "siguiendo las reglas de la sección 3 de la política.")
    tabla = tabla_inventario(asistente.inventario)
    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 Riesgo ALTO", int((tabla["riesgo"] == "ALTO").sum()))
    c2.metric("🟠 Riesgo MEDIO", int((tabla["riesgo"] == "MEDIO").sum()))
    c3.metric("🟢 Riesgo BAJO", int((tabla["riesgo"] == "BAJO").sum()))
    colores = {"ALTO": "background-color:#fecaca;color:#7f1d1d;font-weight:700",
               "MEDIO": "background-color:#fed7aa;color:#7c2d12;font-weight:700",
               "BAJO": "background-color:#bbf7d0;color:#14532d;font-weight:700"}
    estilo = tabla.style.map(lambda v: colores.get(v, ""), subset=["riesgo"])
    st.dataframe(estilo, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- Pestaña: información
with tab_info:
    st.markdown("""
### Cómo funciona
1. **Indexación (una vez):** el PDF se parte en trozos (*chunking*, 400 caracteres con solape de 80), cada trozo se
   convierte en un vector (*embedding*, `gemini-embedding-001`) y se guarda en **FAISS**.
2. **Consulta:** la pregunta se convierte en vector, se recuperan los 4 trozos más parecidos y Gemini responde con un
   **prompt grounded** (solo con esos trozos, citando la fuente; temperatura 0).
3. **Agente ReAct:** el modelo piensa → elige una herramienta (`buscar_politica`, `consultar_inventario`,
   `calcular_riesgo`) → observa el resultado → repite hasta responder. Tiene memoria de 4 turnos, valida las
   entradas con Pydantic y se corta a los 6 pasos.

### Sesgo y límites
* El inventario es de **10 productos de ejemplo**: no representa una droguería real.
* El modelo puede equivocarse o interpretar mal una pregunta: **la decisión final es siempre de una persona**
  (jefe de punto o analista de inventario). El asistente apoya, no reemplaza.
* La política es un documento **ficticio** con fines académicos.

### Datos personales y ley (Colombia)
La app **no solicita ni almacena datos personales**. Aun así, las preguntas viajan a la API de Google, por eso se
advierte no escribir datos personales. En Colombia no hay hoy una ley específica de IA; aplica la **Ley 1581 de 2012**
(protección de datos personales). Más detalle en el README del repositorio.
""")
