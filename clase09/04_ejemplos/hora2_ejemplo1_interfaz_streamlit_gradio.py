# Databricks notebook source
# MAGIC %md
# MAGIC # Hora 2 · Ejemplo 1 — Plantilla de interfaz sencilla (Streamlit, Gradio y Databricks Apps)
# MAGIC **Objetivo:** generar los archivos listos para ejecutar de una interfaz web parametrizada (`app.py` para Streamlit, `gradio_app.py` para Gradio y `app.yaml` para Databricks Apps) conectada al Serving Endpoint del equipo.
# MAGIC **Tiempo estimado:** 15 minutos.
# MAGIC **Concepto que ilustra:** separación de responsabilidades en equipos mixtos (Frontend UI liderado por Desarrollo ↔ Serving Endpoint + RAG liderado por Datos) y portabilidad entre ejecución local y Databricks Apps.
# MAGIC **Requisitos previos:** Serving Endpoint activo y variables de entorno `DATABRICKS_HOST` y `DATABRICKS_TOKEN` (en local) o permisos de Databricks Apps.

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade streamlit gradio requests python-dotenv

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
    "e inventario oficial de dPhone. Si un dato no aparece en las fuentes, lo indicaré."
)
ENDPOINT_NAME = "dphone_endpoint"
VECTOR_INDEX_NAME = "dphone_vs_index"
FUENTES_RESUMEN = [
    "Catálogo oficial de modelos dPhone (Silver/Gold)",
    "Manuales de soporte y garantía dPhone",
    "Tabla de inventario en tiempo real (UC Function)",
]
PREGUNTAS_SUGERIDAS = [
    "¿Qué modelos dPhone existen y en qué se diferencian?",
    "¿Cuál es la política de garantía por daños de agua?",
    "¿Cuántos días de vacaciones da la empresa por ley?",  # Caso fuera de tema
]

# Cambia a True SOLO si deseas lanzar Gradio temporalmente desde el propio notebook
LANZAR_GRADIO_INLINE = False
CARPETA_SALIDA_UI = f"/tmp/ui_{NOMBRE_EQUIPO}"

# COMMAND ----------

import os
from pathlib import Path

out_dir = Path(CARPETA_SALIDA_UI)
out_dir.mkdir(parents=True, exist_ok=True)

# 1) Generamos app.py (Streamlit) listo para correr local o en Databricks Apps
streamlit_code = f'''"""Interfaz Streamlit para el proyecto 'Mi chat especialista' ({NOMBRE_EQUIPO})."""
import os
import time
import requests
import streamlit as st

# Configuración parametrizada del equipo
TEMA_CHAT = {TEMA_CHAT!r}
DESCRIPCION_ALCANCE = {DESCRIPCION_ALCANCE!r}
ENDPOINT_NAME = os.getenv("DATABRICKS_ENDPOINT_NAME", {ENDPOINT_NAME!r})
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST", "").rstrip("/")
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN", "")
MAX_HISTORIAL_ENVIADO = 8  # Ventana deslizante para controlar tokens y costo

FUENTES_RESUMEN = {FUENTES_RESUMEN!r}
PREGUNTAS_SUGERIDAS = {PREGUNTAS_SUGERIDAS!r}

st.set_page_config(page_title=TEMA_CHAT, page_icon="🤖", layout="wide")


def extraer_texto_respuesta(data: dict) -> str:
    """Extrae el texto final soportando Responses API (agentes), Chat Completions y PyFunc."""
    if isinstance(data, dict) and "output" in data:
        for item in reversed(data.get("output", [])):
            if item.get("type") == "message" and isinstance(item.get("content"), list):
                for parte in item["content"]:
                    if parte.get("type") == "output_text" and "text" in parte:
                        return parte["text"]
                    if "text" in parte:
                        return parte["text"]
    if isinstance(data, dict) and "choices" in data and data["choices"]:
        return data["choices"][0].get("message", {{}}).get("content", "")
    if isinstance(data, dict) and "predictions" in data and data["predictions"]:
        return str(data["predictions"][0])
    return str(data)


def consultar_endpoint(mensajes: list[dict]) -> tuple[str, float]:
    """Envía el historial reciente al Serving Endpoint con manejo básico de errores y cold start."""
    if not DATABRICKS_HOST or not DATABRICKS_TOKEN:
        raise ValueError(
            "Faltan DATABRICKS_HOST o DATABRICKS_TOKEN en las variables de entorno."
        )
    url = f"{{DATABRICKS_HOST}}/serving-endpoints/{{ENDPOINT_NAME}}/invocations"
    headers = {{
        "Authorization": f"Bearer {{DATABRICKS_TOKEN}}",
        "Content-Type": "application/json",
    }}
    payload = {{"input": mensajes[-MAX_HISTORIAL_ENVIADO:]}}

    t0 = time.time()
    # Timeout amplio (90s) pensando en posible cold start de scale_to_zero_enabled=True
    resp = requests.post(url, headers=headers, json=payload, timeout=90)
    latencia = time.time() - t0

    if resp.status_code == 401 or resp.status_code == 403:
        raise PermissionError("Error de autenticación o permiso CAN QUERY sobre el endpoint.")
    if resp.status_code == 429:
        raise RuntimeError("Límite de peticiones alcanzado (HTTP 429). Intenta en unos segundos.")
    if resp.status_code >= 500:
        raise ConnectionError(f"El endpoint está iniciando o falló temporalmente (HTTP {{resp.status_code}}).")
    resp.raise_for_status()
    return extraer_texto_respuesta(resp.json()), latencia


# --- Barra lateral informativa para la demo ---
with st.sidebar:
    st.title("🤖 " + TEMA_CHAT)
    st.caption(f"Endpoint: `{{ENDPOINT_NAME}}`")
    st.markdown("**Alcance del especialista:**")
    st.info(DESCRIPCION_ALCANCE)
    st.markdown("**Fuentes autorizadas:**")
    for f in FUENTES_RESUMEN:
        st.markdown(f"- {{f}}")
    if st.button("🗑️ Limpiar conversación", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.header(TEMA_CHAT)
st.caption("Prototipo 'Mi chat especialista' · NODO Universidad EAFIT")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Botones rápidos de prueba para los primeros 10 segundos de la demo
cols = st.columns(len(PREGUNTAS_SUGERIDAS))
prompt_sugerido = None
for idx, texto_btn in enumerate(PREGUNTAS_SUGERIDAS):
    if cols[idx].button(texto_btn, use_container_width=True):
        prompt_sugerido = texto_btn

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("latencia"):
            st.caption(f"⏱️ {{msg['latencia']:.2f}} s")

entrada_usuario = st.chat_input("Escribe tu consulta para el especialista...")
prompt_final = prompt_sugerido or entrada_usuario

if prompt_final is not None:
    if not prompt_final.strip():
        st.warning("Por favor escribe una pregunta antes de enviar.")
    else:
        st.session_state.messages.append({{"role": "user", "content": prompt_final.strip()}})
        with st.chat_message("user"):
            st.markdown(prompt_final.strip())

        with st.chat_message("assistant"):
            with st.spinner("Consultando fuentes (si es la primera llamada puede despertar el endpoint)..."):
                try:
                    historial_api = [
                        {{"role": m["role"], "content": m["content"]}}
                        for m in st.session_state.messages
                    ]
                    respuesta, latencia = consultar_endpoint(historial_api)
                    st.markdown(respuesta)
                    st.caption(f"⏱️ {{latencia:.2f}} s")
                    st.session_state.messages.append(
                        {{"role": "assistant", "content": respuesta, "latencia": latencia}}
                    )
                except Exception as err:
                    st.error(f"No fue posible obtener respuesta: {{err}}")
'''

(out_dir / "app.py").write_text(streamlit_code, encoding="utf-8")
print(f"✅ Archivo Streamlit generado en: {out_dir / 'app.py'}")

# COMMAND ----------

# 2) Generamos gradio_app.py (opción ultracorta) y app.yaml + requirements.txt (Databricks Apps)
gradio_code = f'''"""Interfaz rápida en Gradio para '{TEMA_CHAT}'."""
import os
import requests
import gradio as gr

ENDPOINT_NAME = os.getenv("DATABRICKS_ENDPOINT_NAME", {ENDPOINT_NAME!r})
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST", "").rstrip("/")
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN", "")


def responder(mensaje: str, historial: list):
    if not mensaje or not mensaje.strip():
        return "Escribe una pregunta válida para continuar."
    mensajes_api = []
    for turno in historial:
        # Compatible con formato tuplas (user, bot) o diccionarios
        if isinstance(turno, dict):
            mensajes_api.append({{"role": turno["role"], "content": turno["content"]}})
        else:
            u, a = turno
            mensajes_api.append({{"role": "user", "content": u}})
            if a:
                mensajes_api.append({{"role": "assistant", "content": a}})
    mensajes_api.append({{"role": "user", "content": mensaje.strip()}})

    url = f"{{DATABRICKS_HOST}}/serving-endpoints/{{ENDPOINT_NAME}}/invocations"
    headers = {{"Authorization": f"Bearer {{DATABRICKS_TOKEN}}", "Content-Type": "application/json"}}
    try:
        r = requests.post(url, headers=headers, json={{"input": mensajes_api[-8:]}}, timeout=90)
        r.raise_for_status()
        data = r.json()
        for item in reversed(data.get("output", [])):
            if item.get("type") == "message":
                for c in item.get("content", []):
                    if "text" in c:
                        return c["text"]
        return str(data)
    except Exception as err:
        return f"⚠️ Error temporal consultando al especialista: {{err}}"


demo = gr.ChatInterface(
    fn=responder,
    title={TEMA_CHAT!r},
    description={DESCRIPCION_ALCANCE!r},
    examples={PREGUNTAS_SUGERIDAS!r},
)

if __name__ == "__main__":
    demo.launch(share=False)
'''

app_yaml = f'''command: ["streamlit", "run", "app.py", "--server.port", "8000", "--server.address", "0.0.0.0"]
env:
  - name: "DATABRICKS_ENDPOINT_NAME"
    value: "{ENDPOINT_NAME}"
'''

reqs_txt = "streamlit>=1.38.0\nrequests>=2.31.0\ndatabricks-sdk>=0.30.0\n"

(out_dir / "gradio_app.py").write_text(gradio_code, encoding="utf-8")
(out_dir / "app.yaml").write_text(app_yaml, encoding="utf-8")
(out_dir / "requirements.txt").write_text(reqs_txt, encoding="utf-8")

print("Archivos generados en", out_dir)
for p in sorted(out_dir.iterdir()):
    print(f"  - {p.name} ({p.stat().st_size} bytes)")

# COMMAND ----------

# 3) Instrucciones de ejecución local y opcionalmente lanzamiento en Gradio
print("Para correr Streamlit en tu máquina local:")
print("  export DATABRICKS_HOST='https://<tu-workspace>.cloud.databricks.com'")
print("  export DATABRICKS_TOKEN='<tu-pat-no-compartir>'")
print(f"  streamlit run {out_dir / 'app.py'}")

if LANZAR_GRADIO_INLINE:
    # Toma automáticamente host/token de la sesión actual de Databricks (solo para prueba en vivo)
    os.environ["DATABRICKS_HOST"] = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiUrl().get()
    os.environ["DATABRICKS_TOKEN"] = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
    import importlib.util
    spec = importlib.util.spec_from_file_location("gradio_app", out_dir / "gradio_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.demo.launch(share=True, prevent_thread_lock=True)

# COMMAND ----------

# Salida esperada:
# - Creación de cuatro archivos listos para usar en `/tmp/ui_<equipo>/`: `app.py`, `gradio_app.py`, `app.yaml` y `requirements.txt`.
# - Comandos exactos impresos en pantalla para ejecutar Streamlit localmente o desplegar como Databricks App.
