"""Mini evaluación anti-alucinaciones del RAG (necesita la clave de Gemini).

Uso:  GEMINI_API_KEY=... python evaluar.py
Cada pregunta tiene una palabra clave esperada. Las que NO están en el PDF deben recibir
"No encuentro esa información".
"""
import os
import sys
import time

import pandas as pd

from rag_core import Asistente, GeminiClient

PRUEBAS = [
    ("¿Cuál es la meta institucional de merma por vencimiento?", "1,5"),
    ("¿Cuál es el tiempo de entrega estándar del proveedor?", "4 días"),
    ("¿Entre qué temperaturas se almacenan los productos de cadena de frío?", "2"),
    ("¿Qué método de rotación se usa en el inventario?", "FEFO"),
    ("¿Cuántos días de vacaciones tienen los empleados?", "No encuentro"),
    ("¿Cuál es el salario de un jefe de punto?", "No encuentro"),
]

if __name__ == "__main__":
    clave = os.environ.get("GEMINI_API_KEY")
    if not clave:
        sys.exit("Falta la variable de entorno GEMINI_API_KEY")
    asistente = Asistente(GeminiClient(clave))
    filas = []
    for preg, clave_esperada in PRUEBAS:
        resp, _ = asistente.responder_rag(preg)
        filas.append({"pregunta": preg, "esperado": clave_esperada,
                      "acierto": clave_esperada.lower() in resp.lower(), "respuesta": resp[:100]})
        time.sleep(1)
    tabla = pd.DataFrame(filas)
    print(tabla.to_string(index=False))
    print(f"\nAciertos: {int(tabla['acierto'].sum())} de {len(tabla)}")
