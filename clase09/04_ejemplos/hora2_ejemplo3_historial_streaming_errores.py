# Databricks notebook source
# MAGIC %md
# MAGIC # Hora 2 · Ejemplo 3 — Historial multi-turno, streaming con fallback y manejo resiliente de errores
# MAGIC **Objetivo:** implementar la lógica de sesión conversacional con ventana deslizante de historial, soporte de streaming SSE (con degradación elegante si el endpoint responde en bloque) y reintentos con *exponential backoff* ante `429` o `503` (*cold start*).
# MAGIC **Tiempo estimado:** 15 minutos.
# MAGIC **Concepto que ilustra:** control de crecimiento de tokens en conversaciones largas, latencia percibida (TTFT) y resiliencia HTTP en clientes GenAI.
# MAGIC **Requisitos previos:** Serving Endpoint activo (`ENDPOINT_NAME`).

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade requests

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

MAX_TURNOS_MEMORIA = 3      # 3 turnos = máximo 6 mensajes (user + assistant) enviados al modelo
MAX_REINTENTOS = 3          # Reintentos ante 429 / 503 / Timeout

# COMMAND ----------

import os
import json
import time
import random
import requests

ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST") or ctx.apiUrl().get()
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN") or ctx.apiToken().get()

# 1) Gestor de historial con ventana deslizante (mantiene todo en UI, recorta lo enviado al LLM)
class GestorConversacion:
    """Administra el historial completo de la sesión y la ventana enviada al endpoint."""

    def __init__(self, max_turnos_contexto: int = 3):
        self.max_mensajes_api = max_turnos_contexto * 2
        self.historial_completo: list[dict] = []

    def agregar_usuario(self, texto: str) -> None:
        limpio = (texto or "").strip()
        if not limpio:
            raise ValueError("El mensaje del usuario no puede estar vacío.")
        if len(limpio) > 4000:
            raise ValueError("El mensaje supera el límite de 4000 caracteres.")
        self.historial_completo.append({"role": "user", "content": limpio})

    def agregar_asistente(self, texto: str) -> None:
        self.historial_completo.append({"role": "assistant", "content": texto})

    def obtener_payload_ventana(self) -> list[dict]:
        """Devuelve solo los últimos N mensajes para evitar explosión de tokens."""
        return self.historial_completo[-self.max_mensajes_api:]

# COMMAND ----------

# 2) Cliente resiliente con exponential backoff + jitter y soporte streaming con fallback
def extraer_texto(data: dict) -> str:
    if "output" in data:
        for item in reversed(data.get("output", [])):
            if item.get("type") == "message":
                for c in item.get("content", []):
                    if "text" in c:
                        return c["text"]
    if "choices" in data and data["choices"]:
        return data["choices"][0].get("message", {}).get("content", "")
    return str(data)


def llamar_con_reintentos(
    url: str,
    headers: dict,
    payload: dict,
    max_reintentos: int = 3,
    intentar_stream: bool = False,
) -> tuple[str, float, str]:
    """Ejecuta POST con backoff ante 429/503/Timeout y soporta streaming SSE si el endpoint lo emite."""
    codigos_reintentables = {429, 502, 503, 504}
    ultimo_error = None

    for intento in range(1, max_reintentos + 1):
        t0 = time.time()
        try:
            if intentar_stream:
                payload_stream = {**payload, "stream": True}
                resp = requests.post(url, headers=headers, json=payload_stream, timeout=90, stream=True)
                if resp.status_code == 200 and "text/event-stream" in resp.headers.get("Content-Type", ""):
                    fragmentos = []
                    for linea in resp.iter_lines(decode_unicode=True):
                        if linea and linea.startswith("data:"):
                            dato = linea[5:].strip()
                            if dato == "[DONE]":
                                break
                            try:
                                evt = json.loads(dato)
                                delta = evt.get("delta") or evt.get("choices", [{}])[0].get("delta", {}).get("content", "")
                                if delta:
                                    fragmentos.append(delta)
                            except json.JSONDecodeError:
                                pass
                    if fragmentos:
                        return "".join(fragmentos), time.time() - t0, "sse_stream"
                # Si el endpoint no emitió SSE válido, continuamos con llamada estándar
                if resp.status_code == 200 and "application/json" in resp.headers.get("Content-Type", ""):
                    return extraer_texto(resp.json()), time.time() - t0, "json_fallback"

            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            latencia = time.time() - t0

            if resp.status_code == 200:
                return extraer_texto(resp.json()), latencia, "json_bloque"

            if resp.status_code in codigos_reintentables:
                espera = (2 ** intento) + random.uniform(0.2, 1.0)
                print(f"  ⚠️ HTTP {resp.status_code} (intento {intento}/{max_reintentos}). Reintentando en {espera:.1f}s...")
                time.sleep(espera)
                ultimo_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                continue

            # Errores no reintentables (400, 401, 403, 404)
            raise RuntimeError(f"Error definitivo HTTP {resp.status_code}: {resp.text[:250]}")

        except (requests.Timeout, requests.ConnectionError) as err:
            espera = (2 ** intento) + random.uniform(0.2, 1.0)
            print(f"  ⚠️ Timeout/Conexión (intento {intento}/{max_reintentos}): {err}. Esperando {espera:.1f}s...")
            ultimo_error = str(err)
            time.sleep(espera)

    raise RuntimeError(f"Se agotaron los {max_reintentos} reintentos. Último error: {ultimo_error}")

# COMMAND ----------

# 3) Simulación de una conversación multi-turno real (probando referencia anafórica del historial)
url_endpoint = f"{DATABRICKS_HOST.rstrip('/')}/serving-endpoints/{ENDPOINT_NAME}/invocations"
headers_endpoint = {"Authorization": f"Bearer {DATABRICKS_TOKEN}", "Content-Type": "application/json"}

chat = GestorConversacion(max_turnos_contexto=MAX_TURNOS_MEMORIA)

turnos_usuario = [
    "¿Qué modelos dPhone existen?",
    "De esos modelos que mencionaste, ¿cuál tiene mejor pantalla o características Pro?",
]

for idx, pregunta in enumerate(turnos_usuario, start=1):
    print(f"\n--- Turno {idx} ---")
    print(f"Usuario: {pregunta}")
    chat.agregar_usuario(pregunta)
    payload = {"input": chat.obtener_payload_ventana()}
    print(f"Mensajes enviados al endpoint (ventana): {len(payload['input'])}")

    respuesta, latencia, modo = llamar_con_reintentos(
        url_endpoint,
        headers_endpoint,
        payload,
        max_reintentos=MAX_REINTENTOS,
        intentar_stream=True,
    )
    chat.agregar_asistente(respuesta)
    print(f"Asistente ({modo} | {latencia:.2f}s): {respuesta[:350]}...")

# COMMAND ----------

# 4) Prueba controlada de manejo de errores (endpoint inexistente y mensaje vacío)
print("\n=== PRUEBAS DE MANEJO DE ERRORES ===")
try:
    chat.agregar_usuario("   ")
except ValueError as e:
    print(f"✅ Validación de entrada vacía capturada correctamente: {e}")

try:
    llamar_con_reintentos(
        f"{DATABRICKS_HOST.rstrip('/')}/serving-endpoints/endpoint_que_no_existe_123/invocations",
        headers_endpoint,
        {"input": [{"role": "user", "content": "hola"}]},
        max_reintentos=1,
    )
except RuntimeError as e:
    print(f"✅ Error HTTP 404 capturado sin reintentos inútiles: {str(e)[:120]}...")

# COMMAND ----------

# Salida esperada:
# - Conversación de 2 turnos donde el turno 2 usa el historial del turno 1 enviado mediante ventana deslizante.
# - Indicador del modo de respuesta (`sse_stream`, `json_fallback` o `json_bloque`) y latencia por turno.
# - Captura controlada tanto de entrada vacía como de HTTP 404 sin caída abrupta de la aplicación.
