# Databricks notebook source
# MAGIC %md
# MAGIC # Ejercicio Hora 2 (Solución) — Interfaz mínima (Streamlit/Gradio) conectada por REST
# MAGIC **Objetivo:** solución completa que implementa el cliente REST con ventana deslizante y manejo de errores, genera la aplicación Streamlit (`app.py`) + `app.yaml` para Databricks Apps y ejecuta una validación multi-turno de 3 mensajes.
# MAGIC **Tiempo estimado:** 20 minutos.
# MAGIC **Concepto que ilustra:** integración desacoplada entre interfaz web y Databricks Model Serving.
# MAGIC **Requisitos previos:** endpoint activo en Model Serving.

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade streamlit gradio requests

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# ==============================================================================
# PARÁMETROS EDITABLES DEL EQUIPO
# ==============================================================================
NOMBRE_EQUIPO = "equipo_demo_dphone"
TEMA_CHAT = "Especialista en Smartphones dPhone"
DESCRIPCION_ALCANCE = (
    "Respondo únicamente con base en fichas técnicas, manuales de soporte "
    "e inventario oficial de dPhone. Si no tengo el dato, lo diré claramente."
)
ENDPOINT_NAME = "dphone_endpoint"
PREGUNTAS_SUGERIDAS = [
    "¿Qué modelos dPhone existen actualmente?",
    "¿Qué características tiene el dPhone D1 Fold?",
    "¿Cuál es la tasa de interés hipotecario hoy?",  # Fuera de tema
]
MAX_MENSAJES_HISTORIAL = 8

# COMMAND ----------

import os
import time
from pathlib import Path
import requests

ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST") or ctx.apiUrl().get()
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN") or ctx.apiToken().get()

# COMMAND ----------

# 1) Extractor polimórfico y cliente REST con manejo de errores y reintento ante 503/429
def extraer_texto_respuesta(data: dict) -> str:
    if isinstance(data, dict) and "output" in data:
        for item in reversed(data.get("output", [])):
            if item.get("type") == "message" and isinstance(item.get("content"), list):
                for parte in item["content"]:
                    if isinstance(parte, dict) and "text" in parte:
                        return parte["text"]
    if isinstance(data, dict) and "choices" in data and data["choices"]:
        return data["choices"][0].get("message", {}).get("content", "")
    if isinstance(data, dict) and "predictions" in data and data["predictions"]:
        return str(data["predictions"][0])
    return str(data)


def consultar_endpoint(
    mensajes: list[dict],
    host: str,
    token: str,
    endpoint_name: str,
    reintentos: int = 2,
) -> tuple[str, float]:
    if not host or not token:
        raise ValueError("Credenciales faltantes: configura DATABRICKS_HOST y DATABRICKS_TOKEN.")

    url = f"{host.rstrip('/')}/serving-endpoints/{endpoint_name}/invocations"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {"input": mensajes[-MAX_MENSAJES_HISTORIAL:]}

    ultimo_error = None
    for intento in range(1, reintentos + 2):
        t0 = time.time()
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            latencia = time.time() - t0
            if resp.status_code == 200:
                return extraer_texto_respuesta(resp.json()), latencia
            if resp.status_code in (401, 403):
                raise PermissionError("Token inválido o sin permiso CAN QUERY en el endpoint.")
            if resp.status_code in (429, 502, 503, 504) and intento <= reintentos:
                espera = 2 ** intento
                print(f"  ⚠️ HTTP {resp.status_code}. Reintentando en {espera}s...")
                time.sleep(espera)
                ultimo_error = f"HTTP {resp.status_code}"
                continue
            resp.raise_for_status()
        except (requests.Timeout, requests.ConnectionError) as err:
            if intento <= reintentos:
                time.sleep(2 ** intento)
                ultimo_error = str(err)
                continue
            raise ConnectionError(f"Error de red/timeout contra el endpoint: {err}") from err

    raise RuntimeError(f"No se pudo completar la petición tras reintentos ({ultimo_error}).")

# COMMAND ----------

# 2) Generación de app.py (Streamlit) + app.yaml (Databricks Apps) sin secretos quemados
carpeta_app = Path(f"/tmp/mi_app_{NOMBRE_EQUIPO}")
carpeta_app.mkdir(parents=True, exist_ok=True)

codigo_streamlit = f'''import os
import time
import requests
import streamlit as st

TEMA_CHAT = {TEMA_CHAT!r}
DESCRIPCION_ALCANCE = {DESCRIPCION_ALCANCE!r}
ENDPOINT_NAME = os.getenv("DATABRICKS_ENDPOINT_NAME", {ENDPOINT_NAME!r})
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST", "").rstrip("/")
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN", "")
PREGUNTAS_SUGERIDAS = {PREGUNTAS_SUGERIDAS!r}
MAX_MENSAJES_HISTORIAL = {MAX_MENSAJES_HISTORIAL}

st.set_page_config(page_title=TEMA_CHAT, page_icon="🤖", layout="wide")


def extraer_texto_respuesta(data: dict) -> str:
    if isinstance(data, dict) and "output" in data:
        for item in reversed(data.get("output", [])):
            if item.get("type") == "message" and isinstance(item.get("content"), list):
                for parte in item["content"]:
                    if isinstance(parte, dict) and "text" in parte:
                        return parte["text"]
    if isinstance(data, dict) and "choices" in data and data["choices"]:
        return data["choices"][0].get("message", {{}}).get("content", "")
    return str(data)


def consultar_endpoint(mensajes: list[dict]) -> tuple[str, float]:
    if not DATABRICKS_HOST or not DATABRICKS_TOKEN:
        raise ValueError("Configura DATABRICKS_HOST y DATABRICKS_TOKEN en tu entorno.")
    url = f"{{DATABRICKS_HOST}}/serving-endpoints/{{ENDPOINT_NAME}}/invocations"
    headers = {{"Authorization": f"Bearer {{DATABRICKS_TOKEN}}", "Content-Type": "application/json"}}
    t0 = time.time()
    resp = requests.post(url, headers=headers, json={{"input": mensajes[-MAX_MENSAJES_HISTORIAL:]}}, timeout=90)
    latencia = time.time() - t0
    if resp.status_code in (401, 403):
        raise PermissionError("Sin permisos o token expirado (401/403).")
    if resp.status_code == 429:
        raise RuntimeError("Demasiadas solicitudes (429). Espera unos segundos.")
    if resp.status_code >= 500:
        raise ConnectionError(f"Endpoint despertando o no disponible ({{resp.status_code}}). Reintenta.")
    resp.raise_for_status()
    return extraer_texto_respuesta(resp.json()), latencia


with st.sidebar:
    st.title("🤖 " + TEMA_CHAT)
    st.info(DESCRIPCION_ALCANCE)
    st.caption(f"Endpoint conectado: `{{ENDPOINT_NAME}}`")
    if st.button("Limpiar chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.header(TEMA_CHAT)
if "messages" not in st.session_state:
    st.session_state.messages = []

cols = st.columns(len(PREGUNTAS_SUGERIDAS))
sugerida = None
for i, q in enumerate(PREGUNTAS_SUGERIDAS):
    if cols[i].button(q, use_container_width=True):
        sugerida = q

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

entrada = st.chat_input("Escribe tu consulta...")
prompt = sugerida or entrada

if prompt is not None:
    if not prompt.strip():
        st.warning("Escribe una pregunta no vacía.")
    else:
        st.session_state.messages.append({{"role": "user", "content": prompt.strip()}})
        with st.chat_message("user"):
            st.markdown(prompt.strip())
        with st.chat_message("assistant"):
            with st.spinner("Consultando fuentes del especialista..."):
                try:
                    api_msgs = [{{"role": x["role"], "content": x["content"]}} for x in st.session_state.messages]
                    txt, lat = consultar_endpoint(api_msgs)
                    st.markdown(txt)
                    st.caption(f"⏱️ {{lat:.2f}} s")
                    st.session_state.messages.append({{"role": "assistant", "content": txt}})
                except Exception as e:
                    st.error(f"Error al consultar el endpoint: {{e}}")
'''

(carpeta_app / "app.py").write_text(codigo_streamlit, encoding="utf-8")
(carpeta_app / "app.yaml").write_text(
    f'command: ["streamlit", "run", "app.py", "--server.port", "8000", "--server.address", "0.0.0.0"]\n'
    f'env:\n  - name: "DATABRICKS_ENDPOINT_NAME"\n    value: "{ENDPOINT_NAME}"\n',
    encoding="utf-8",
)
print(f"✅ Archivos creados en {carpeta_app}: app.py y app.yaml")
print(f"Para lanzar local: streamlit run {carpeta_app / 'app.py'}")

# COMMAND ----------

# 3) Prueba multi-turno de 3 mensajes validando el historial con ventana deslizante
historial = []
turnos = [
    "Hola, ¿qué modelos dPhone tienes disponibles?",
    "De esos modelos, ¿cuál tiene pantalla plegable?",
    "¿Y qué puedes decirme sobre su garantía o soporte?",
]

for idx, pregunta in enumerate(turnos, 1):
    historial.append({"role": "user", "content": pregunta})
    respuesta, lat = consultar_endpoint(historial, DATABRICKS_HOST, DATABRICKS_TOKEN, ENDPOINT_NAME)
    historial.append({"role": "assistant", "content": respuesta})
    print(f"\n[Turno {idx} | {lat:.2f}s] Usuario: {pregunta}")
    print(f"Especialista: {respuesta[:300]}...")

# COMMAND ----------

# Salida esperada:
# - Archivos `app.py` y `app.yaml` listos en `/tmp/mi_app_<equipo>/`.
# - Ejecución exitosa de 3 turnos consecutivos manteniendo contexto conversacional y mostrando latencia por turno.
