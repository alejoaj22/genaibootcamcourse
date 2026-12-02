# Databricks notebook source
# MAGIC %md
# MAGIC # Hora 2 · Ejemplo 2 — Cliente REST desacoplado y contrato JSON del endpoint
# MAGIC **Objetivo:** demostrar cómo cualquier aplicación externa (Streamlit, React, FastAPI o backend Node/Python) consume el Serving Endpoint mediante HTTP REST, parsea distintos formatos de respuesta y valida la conectividad con pruebas automatizadas.
# MAGIC **Tiempo estimado:** 15 minutos.
# MAGIC **Concepto que ilustra:** contrato API REST (`/serving-endpoints/<nombre>/invocations`), seguridad de credenciales con variables de entorno/`dbutils.secrets` y parser polimórfico de respuestas.
# MAGIC **Requisitos previos:** endpoint desplegado en Model Serving (ej. `dphone_endpoint` o el del equipo).

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade requests databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# ==============================================================================
# PARÁMETROS EDITABLES DEL EQUIPO
# ==============================================================================
NOMBRE_EQUIPO = "equipo_demo_dphone"
TEMA_CHAT = "Soporte técnico y catálogo de smartphones dPhone"
ENDPOINT_NAME = "dphone_endpoint"
VECTOR_INDEX_NAME = "dphone_vs_index"
CONSULTA_PRUEBA = "¿Qué modelos de dPhone tienen disponibles y qué características destacan?"

# COMMAND ----------

import os
import json
import time
import requests

# En Databricks obtenemos host y token del contexto de sesión sin quemarlos en código;
# fuera de Databricks, se leen de variables de entorno (.env) o Secrets Manager.
ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST") or ctx.apiUrl().get()
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN") or ctx.apiToken().get()

def enmascarar_token(token: str) -> str:
    if not token or len(token) < 10:
        return "***"
    return f"{token[:6]}...{token[-4:]}"

print(f"Host destino:   {DATABRICKS_HOST}")
print(f"Token en uso:   {enmascarar_token(DATABRICKS_TOKEN)}")
print(f"Endpoint:       {ENDPOINT_NAME}")

# COMMAND ----------

# 1) Parser polimórfico para respuestas de Databricks Model Serving
def extraer_respuesta_agente(payload_respuesta: dict) -> dict:
    """Extrae texto final y metadatos (herramientas llamadas si existen) desde el JSON."""
    resultado = {
        "formato_detectado": "desconocido",
        "texto": "",
        "herramientas_usadas": [],
    }

    if not isinstance(payload_respuesta, dict):
        resultado["texto"] = str(payload_respuesta)
        return resultado

    # Caso A: Responses API / Databricks Agent Framework (Clases 7-8)
    if "output" in payload_respuesta and isinstance(payload_respuesta["output"], list):
        resultado["formato_detectado"] = "responses_agent"
        for item in payload_respuesta["output"]:
            if item.get("type") == "function_call" and item.get("name"):
                resultado["herramientas_usadas"].append(item["name"])
        for item in reversed(payload_respuesta["output"]):
            if item.get("type") == "message" and isinstance(item.get("content"), list):
                for parte in item["content"]:
                    if isinstance(parte, dict) and "text" in parte:
                        resultado["texto"] = parte["text"]
                        return resultado

    # Caso B: Chat Completions (OpenAI / Foundation Model APIs)
    if "choices" in payload_respuesta and payload_respuesta["choices"]:
        resultado["formato_detectado"] = "chat_completions"
        resultado["texto"] = payload_respuesta["choices"][0].get("message", {}).get("content", "")
        return resultado

    # Caso C: PyFunc clásico
    if "predictions" in payload_respuesta and payload_respuesta["predictions"]:
        resultado["formato_detectado"] = "pyfunc_predictions"
        resultado["texto"] = str(payload_respuesta["predictions"][0])
        return resultado

    resultado["texto"] = json.dumps(payload_respuesta, ensure_ascii=False)[:500]
    return resultado

# COMMAND ----------

# 2) Cliente REST puro con requests (el mismo código corre en Streamlit, FastAPI o CLI)
def invocar_endpoint_rest(
    host: str,
    token: str,
    endpoint_name: str,
    mensajes: list[dict],
    timeout_seg: int = 90,
) -> dict:
    url = f"{host.rstrip('/')}/serving-endpoints/{endpoint_name}/invocations"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    body = {"input": mensajes}

    t0 = time.time()
    resp = requests.post(url, headers=headers, json=body, timeout=timeout_seg)
    latencia_s = time.time() - t0

    if resp.status_code != 200:
        return {
            "ok": False,
            "status_code": resp.status_code,
            "latencia_s": latencia_s,
            "error": resp.text[:400],
        }

    data = resp.json()
    parseado = extraer_respuesta_agente(data)
    return {
        "ok": True,
        "status_code": 200,
        "latencia_s": latencia_s,
        **parseado,
    }

# COMMAND ----------

# 3) Prueba de contrato REST contra el endpoint configurado
resultado_rest = invocar_endpoint_rest(
    host=DATABRICKS_HOST,
    token=DATABRICKS_TOKEN,
    endpoint_name=ENDPOINT_NAME,
    mensajes=[{"role": "user", "content": CONSULTA_PRUEBA}],
)

print("=== RESULTADO DE PRUEBA REST ===")
print(json.dumps(resultado_rest, indent=2, ensure_ascii=False))

# COMMAND ----------

# 4) Validación unitaria del parser con los 3 formatos posibles (sin depender de red)
assert extraer_respuesta_agente({"choices": [{"message": {"content": "Hola"}}]})["texto"] == "Hola"
assert extraer_respuesta_agente({"predictions": ["OK"]})["texto"] == "OK"
assert extraer_respuesta_agente({
    "output": [
        {"type": "function_call", "name": "buscar_docs"},
        {"type": "message", "content": [{"type": "output_text", "text": "Respuesta RAG"}]},
    ]
})["herramientas_usadas"] == ["buscar_docs"]
print("✅ Pruebas unitarias de contrato JSON aprobadas.")

# COMMAND ----------

# Salida esperada:
# - Impresión segura de host y token enmascarado.
# - Respuesta JSON estructurada con `ok: True`, `latencia_s`, `formato_detectado`, `herramientas_usadas` y `texto`.
# - Mensaje de confirmación de las pruebas unitarias del parser polimórfico.
