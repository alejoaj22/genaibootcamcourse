# Databricks notebook source
# MAGIC %md
# MAGIC # Ejercicio Hora 2 (Starter) — Interfaz mínima (Streamlit/Gradio) conectada por REST
# MAGIC **Objetivo:** completar los `# TODO` para generar y probar una interfaz conversacional mínima contra el endpoint del equipo con historial de sesión y manejo de errores.
# MAGIC **Tiempo estimado:** 20 minutos.
# MAGIC **Concepto que ilustra:** consumo REST de Serving Endpoints, gestión de estado conversacional con ventana deslizante y seguridad de credenciales.
# MAGIC **Requisitos previos:** endpoint del equipo en estado `READY`.

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade streamlit gradio requests

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# ==============================================================================
# TODO 1: PARAMETRIZA LOS DATOS DE TU CHAT ESPECIALISTA
# ==============================================================================
NOMBRE_EQUIPO = "equipo_demo_dphone"
TEMA_CHAT = "Especialista en Smartphones dPhone"
DESCRIPCION_ALCANCE = "Respondo únicamente con información verificada de nuestras fuentes oficiales."
ENDPOINT_NAME = "dphone_endpoint"
PREGUNTAS_SUGERIDAS = [
    "Pregunta sugerida 1 de tu tema",
    "Pregunta sugerida 2 de tu tema",
    "Pregunta fuera de tema para probar abstención",
]
MAX_MENSAJES_HISTORIAL = 8  # Ventana deslizante

# COMMAND ----------

import os
import time
import requests

# TODO 2: Lee DATABRICKS_HOST y DATABRICKS_TOKEN sin quemar secretos en texto plano.
# En Databricks puedes usar el contexto temporal para la prueba en notebook;
# en tu app local usa os.getenv("DATABRICKS_HOST") y os.getenv("DATABRICKS_TOKEN").
ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST") or ctx.apiUrl().get()
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN") or ctx.apiToken().get()

# COMMAND ----------

# TODO 3: Completa el extractor de respuesta y el cliente REST con manejo de errores (401/429/503)
def extraer_texto_respuesta(data: dict) -> str:
    # TODO: Recorre reversed(data.get("output", [])) buscando item["type"] == "message" y extrae text
    # TODO: Agrega fallback para "choices" o str(data)
    raise NotImplementedError("Completa extraer_texto_respuesta()")

def consultar_endpoint(mensajes: list[dict], host: str, token: str, endpoint_name: str) -> tuple[str, float]:
    # TODO: Construye URL: f"{host.rstrip('/')}/serving-endpoints/{endpoint_name}/invocations"
    # TODO: Envía solo mensajes[-MAX_MENSAJES_HISTORIAL:] con timeout=90
    # TODO: Maneja status_code 401/403, 429 y >=500 (cold start) con mensajes claros
    raise NotImplementedError("Completa consultar_endpoint()")

# COMMAND ----------

# TODO 4: Escribe el archivo app.py de Streamlit en /tmp/mi_app_<equipo>/app.py
# Incluye: st.sidebar con TEMA_CHAT y DESCRIPCION_ALCANCE, st.session_state.messages,
# botones para PREGUNTAS_SUGERIDAS y captura de excepciones con st.error()

# ruta_app = f"/tmp/mi_app_{NOMBRE_EQUIPO}/app.py"
# TODO: Generar el archivo app.py y mostrar el comando `streamlit run ...`

# COMMAND ----------

# TODO 5: Ejecuta una prueba multi-turno de 3 mensajes desde el notebook para validar el cliente
# historial = []
# turnos = ["Hola, ¿qué temas dominas?", PREGUNTAS_SUGERIDAS[0], "Profundiza un poco más en el último punto que mencionaste"]
# ...

# Salida esperada:
# - Archivo `app.py` (o `gradio_app.py`) generado sin tokens quemados en el código.
# - Prueba exitosa de 3 turnos consecutivos mostrando respuesta y latencia de cada turno.
