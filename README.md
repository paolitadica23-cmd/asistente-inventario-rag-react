# 📦 Asistente de Inventario y Riesgo de Vencimiento (RAG + Agente ReAct)

Proyecto Final — Inteligencia Artificial 1 · Ingeniería de Sistemas · Institución Universitaria de Colombia
**Autora:** Angie Paola Díaz Cárdenas · **Docente:** Amaury Giovanni Méndez Aguirre · **Fecha:** diciembre de 2026

🔗 **App en vivo:** `PEGAR-AQUÍ-LA-URL-DE-STREAMLIT`
🎥 **Sustentación (video):** `PEGAR-AQUÍ-EL-ENLACE-DEL-VIDEO`

---

## 1. Problema e impacto

En una droguería o tienda con muchos productos con fecha de caducidad, el personal debe decidir cada día qué hacer con lo que está por vencerse: ¿hacer descuento?, ¿devolver al proveedor?, ¿retirar y dar de baja? Hoy esa decisión depende de que alguien **recuerde la política** de la empresa y **calcule a mano** cuánto tiempo tardará en venderse el stock.

Esto genera tres problemas:

1. **Pérdidas por vencimiento** (merma) cuando la decisión llega tarde.
2. **Decisiones distintas** entre personas, porque la política está en un PDF largo que casi nadie relee.
3. **Tiempo perdido** buscando la regla correcta y haciendo cuentas.

**Solución:** un asistente en lenguaje natural que (a) responde preguntas sobre la política **citando el fragmento exacto** (RAG), y (b) razona paso a paso con datos del inventario para recomendar una acción (agente ReAct).

**Impacto esperado** (cualitativo): decisiones más rápidas, consistentes y trazables; menos productos vencidos en estantería. *No se afirman cifras de ahorro: la política y el inventario de este repositorio son **ficticios y de demostración**.* El usuario final natural es el jefe de punto o el auxiliar de inventario; la decisión final siempre la toma una persona.

## 2. Arquitectura

```mermaid
flowchart LR
    U[Usuario en Streamlit] --> A[Agente ReAct]
    A -->|Pensamiento| L[Gemini LLM]
    A -->|Acción| T{Herramientas}
    T --> T1[buscar_politica<br/>RAG]
    T --> T2[consultar_inventario<br/>CSV]
    T --> T3[calcular_riesgo<br/>reglas]
    T1 --> F[(FAISS<br/>12 fragmentos)]
    T2 --> D[(inventario_demo.csv)]
    T -->|Observación| A
    A -->|Respuesta final| U
```

**Pipeline RAG:** PDF → limpieza de saltos de línea → fragmentos de 400 caracteres con solapamiento de 80 (respetando párrafos) → *embeddings* `gemini-embedding-001` (768 dimensiones, normalizados) → índice FAISS `IndexFlatIP` (similitud coseno) → top-4 → *prompt* con instrucción de responder **solo** con el contexto y, si no está, decir *"No encuentro esa información en la política de inventario."*

**Agente ReAct:** ciclo *Pensamiento → Acción → Observación* (máximo 6 pasos). Salida estructurada en JSON validada con Pydantic. Memoria de los últimos 4 turnos. Si el modelo pide una herramienta que no existe, el agente lo registra y continúa sin romperse.

**Reglas de riesgo (de la política):** ALTO si faltan ≤ 30 días o la cobertura supera los días restantes; MEDIO si faltan 31–90 días o la cobertura ≥ 70 % de los días restantes; BAJO en otro caso.

## 3. Tecnologías

Python 3.11 · Streamlit · Google Gemini (`gemini-3.5-flash-lite` y `gemini-embedding-001`) · FAISS · pypdf · LangChain Text Splitters · Pydantic · pandas · pytest.

## 4. Estructura del repositorio

```
├── app.py                 # Interfaz Streamlit (4 pestañas)
├── rag_core.py            # RAG, herramientas y agente ReAct (sin dependencia de Streamlit)
├── evaluar.py             # Evaluación anti-alucinaciones (6 preguntas)
├── data/
│   ├── Politica_Inventario_Riesgo_Vencimiento.pdf   # Política (ficticia)
│   └── inventario_demo.csv                          # 10 productos (ficticios, ya limpios)
├── tests/                 # 18 pruebas sin conexión (modelo simulado)
├── .streamlit/secrets.toml.example
├── requirements.txt
└── README.md
```

## 5. Datos

- **Política:** PDF de 2 páginas escrito para este proyecto (empresa ficticia "Droguería Modelo").
- **Inventario:** 10 productos con `producto, categoria, stock, ventas_diarias, dias_para_vencer, cadena_frio`. Sin valores nulos ni duplicados; no contiene datos personales.
- **Limpieza:** el texto del PDF trae saltos de línea a mitad de frase; la función `_limpiar` los une antes de fragmentar para que cada regla (por ejemplo, las acciones de riesgo ALTO) quede completa en un solo fragmento. Esto corrigió un error real: sin ella, el agente mezclaba acciones de riesgo MEDIO y ALTO.

## 6. Cómo ejecutarlo

```bash
git clone https://github.com/<usuario>/asistente-inventario-rag-react.git
cd asistente-inventario-rag-react
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # pega tu clave de Google AI Studio
streamlit run app.py
```

La clave también puede ir como variable de entorno `GEMINI_API_KEY`. **Nunca se sube al repositorio** (`.gitignore`).

### Despliegue en Streamlit Community Cloud
1. Subir el repositorio a GitHub (público).
2. En share.streamlit.io → *Create app* → elegir el repositorio, rama `main`, archivo `app.py`.
3. En *Advanced settings → Secrets* pegar: `GEMINI_API_KEY = "tu-clave"`.
4. *Deploy*.

## 7. Evaluación

- **Pruebas automáticas** (`python -m pytest -q`): 18 pruebas sin API que verifican la clasificación de riesgo de los 10 productos y sus valores límite, que el fragmento de riesgo ALTO quede completo, las herramientas, el ciclo del agente, la memoria y que la app arranque.
- **Anti-alucinación** (`python evaluar.py`, requiere clave): 6 preguntas, 4 con respuesta en el PDF y 2 que **no** están (vacaciones, salario). Resultado obtenido en la validación del notebook: **6/6** — las dos preguntas fuera de la política recibieron "No encuentro esa información…".
- Ejemplo de agente: *"¿Qué hago con la Amoxicilina?"* → consulta inventario, calcula riesgo ALTO, busca la política y recomienda descuento hasta 30 % (aprobado por el jefe de punto) y evalúa devolución o retiro según los días.

## 8. Análisis de sesgo y limitaciones

| Riesgo | Descripción | Mitigación |
|---|---|---|
| Sesgo de datos | Solo 10 productos ficticios y una política; no representa una droguería real, otras categorías ni otras temporadas de venta. | Se declara como demostración; antes de usarlo en real habría que validar con datos propios. |
| Sesgo del modelo | Gemini puede reproducir sesgos del entrenamiento o redactar con más seguridad de la que tiene. | Temperatura 0, respuesta limitada al contexto y cita del fragmento. |
| Alucinación | El modelo podría inventar reglas. | *Prompt* con negativa explícita + evaluación con preguntas fuera de la política. |
| Sesgo de automatización | Una persona podría aceptar la recomendación sin revisarla. | La app muestra los pasos y fragmentos usados; las acciones (descuento, baja) requieren aprobación humana según la política. |
| Cobertura simplificada | La cobertura asume ventas diarias constantes. | Se documenta; no considera estacionalidad. |
| Inyección de instrucciones | Un texto del usuario podría intentar cambiar las reglas del agente. | Validación Pydantic, herramientas limitadas a lectura, máximo 6 pasos, entrada de hasta 400 caracteres. No se afirma que sea inmune. |
| Privacidad | El texto escrito se envía a la API de Google. | Aviso en la app: no ingresar datos personales. El repositorio no contiene datos personales. |

## 9. Marco legal en Colombia (a diciembre de 2026)

> Resumen informativo basado en fuentes secundarias; no es asesoría jurídica y debe verificarse en las fuentes oficiales.

- **No existe una ley integral de IA** en Colombia. El **CONPES 4144 de 2025** define la política nacional de IA; es una guía de política pública, no una obligación directa para las empresas.
- **Ley 1581 de 2012 y Decreto 1377 de 2013:** protección de datos personales. Este proyecto no trata datos personales, pero si se usara con datos de clientes o empleados aplicaría (autorización, finalidad, seguridad).
- **Superintendencia de Industria y Comercio (SIC), Circular Externa 002 de 2024:** orientaciones sobre tratamiento de datos personales en sistemas de IA (por ejemplo, evaluar impacto y privacidad desde el diseño).
- **Proyectos de ley en trámite** (PL 025/2026 Cámara y PL 065/2026 Senado) buscan regular la IA; aún no son ley.
- **Referencia internacional:** el Reglamento de IA de la Unión Europea (AI Act) clasifica sistemas por riesgo. Este asistente sería de **riesgo mínimo/limitado** (apoya decisiones de inventario, no afecta derechos de personas), con buenas prácticas de transparencia: se informa que es un sistema de IA y se muestra su razonamiento.

## 10. Trabajo futuro

Conectar el inventario a una base de datos real; alertas automáticas diarias; más productos y políticas; evaluar con más preguntas; considerar estacionalidad en la cobertura.

## 11. Autoría y uso de herramientas

Proyecto desarrollado por Angie Paola Díaz Cárdenas. Se utilizó un asistente de IA (Claude, de Anthropic) como apoyo en programación, pruebas y redacción; el diseño, la revisión y la sustentación son de la autora. La política y los datos son ficticios.
