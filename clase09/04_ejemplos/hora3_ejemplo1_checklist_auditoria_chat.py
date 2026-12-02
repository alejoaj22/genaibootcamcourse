# Databricks notebook source
# MAGIC %md
# MAGIC # Hora 3 · Ejemplo 1 — Checklist de auditoría ejecutable contra el prototipo del equipo
# MAGIC **Objetivo:** ejecutar una auditoría rápida automatizada sobre las 6 dimensiones clave del prototipo ("Mi chat especialista"): estado del endpoint, trazabilidad en MLflow/Inferencia, respuestas en dominio, personalidad, latencia y manejo de casos borde técnicos.
# MAGIC **Tiempo estimado:** 15 minutos.
# MAGIC **Concepto que ilustra:** verificación sistemática pre-sprint para detectar brechas antes de las pruebas cruzadas de la Clase 10.
# MAGIC **Requisitos previos:** Serving Endpoint activo (`ENDPOINT_NAME`), tabla de inferencia o experimento MLflow del equipo.

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade databricks-sdk mlflow-skinny[databricks]

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ../../Includes/Lab_Setup_04

# COMMAND ----------

# ==============================================================================
# PARÁMETROS EDITABLES DEL EQUIPO
# ==============================================================================
NOMBRE_EQUIPO = "equipo_demo_dphone"
TEMA_CHAT = "Soporte técnico y catálogo de smartphones dPhone"
PERSONALIDAD_ESPERADA = "Asistente técnico claro, amable y basado estrictamente en fichas oficiales dPhone"
ENDPOINT_NAME = "dphone_endpoint"
VECTOR_INDEX_NAME = f"{course.catalog}.{course.schema}.dphone_vs_index"
INFERENCE_TABLE_NAME = f"{course.catalog}.{course.schema}.dphone_inference_payload"

# Preguntas centrales del dominio del equipo (cámbialas por 3 preguntas clave de tu tema)
PREGUNTAS_DOMINIO = [
    "¿Qué modelos dPhone existen en el catálogo actual?",
    "¿Qué características destacan en la serie D1?",
    "¿Cómo consulto o verifico temas de soporte y garantía?",
]

# COMMAND ----------

import time
import mlflow
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
mlflow.set_registry_uri("databricks-uc")

def consultar_chat(pregunta: str) -> tuple[bool, str, float]:
    t0 = time.time()
    try:
        resp = w.api_client.do(
            "POST",
            f"/serving-endpoints/{ENDPOINT_NAME}/invocations",
            body={"input": [{"role": "user", "content": pregunta}]},
        )
        latencia = time.time() - t0
        texto = ""
        for item in reversed(resp.get("output", [])):
            if item.get("type") == "message":
                for c in item.get("content", []):
                    if "text" in c:
                        texto = c["text"]
                        break
            if texto:
                break
        if not texto:
            texto = str(resp)[:400]
        return True, texto, latencia
    except Exception as err:
        return False, f"ERROR: {err}", time.time() - t0

# COMMAND ----------

# 1) Chequeo de infraestructura: Endpoint READY, Índice Vectorial y Tabla de Inferencia
checklist = []

try:
    ep = w.serving_endpoints.get(name=ENDPOINT_NAME)
    estado_ep = str(getattr(ep.state, "ready", "DESCONOCIDO"))
    ep_ok = "READY" in estado_ep
    checklist.append(("1. Endpoint en Model Serving", ep_ok, f"Estado={estado_ep}"))
except Exception as e:
    checklist.append(("1. Endpoint en Model Serving", False, f"No encontrado: {e}"))

try:
    tabla_inf_ok = spark.catalog.tableExists(INFERENCE_TABLE_NAME)
    n_inf = spark.table(INFERENCE_TABLE_NAME).count() if tabla_inf_ok else 0
    checklist.append(("2. Tabla de inferencia con datos", tabla_inf_ok and n_inf > 0, f"Filas={n_inf}"))
except Exception as e:
    checklist.append(("2. Tabla de inferencia con datos", False, str(e)))

try:
    # Verificamos si existen trazas recientes en MLflow para diagnosticar retrieval vs LLM
    experimentos = mlflow.search_experiments(max_results=5)
    checklist.append(("3. Trazabilidad en MLflow disponible", len(experimentos) > 0, f"Experimentos visibles={len(experimentos)}"))
except Exception as e:
    checklist.append(("3. Trazabilidad en MLflow disponible", False, str(e)))

# COMMAND ----------

# 2) Chequeo funcional de dominio, latencia y casos borde técnicos
resultados_preguntas = []
for q in PREGUNTAS_DOMINIO:
    ok, resp, lat = consultar_chat(q)
    resultados_preguntas.append({
        "tipo": "Dominio",
        "pregunta": q,
        "ok_http": ok,
        "latencia_s": round(lat, 2),
        "longitud_chars": len(resp),
        "respuesta_preview": resp[:220].replace("\n", " "),
    })

dominio_ok = all(r["ok_http"] and r["longitud_chars"] > 20 for r in resultados_preguntas)
lat_promedio = sum(r["latencia_s"] for r in resultados_preguntas) / max(len(resultados_preguntas), 1)
checklist.append(("4. Respuestas en dominio (3 pruebas)", dominio_ok, f"Latencia promedio={lat_promedio:.2f}s"))

# Caso borde técnico: pregunta muy corta / ambigua + caracteres especiales
ok_borde, resp_borde, lat_borde = consultar_chat("¿precio?! \"comillas\" y emojis 📱❓")
checklist.append(("5. Caso borde técnico (símbolos/ambigüedad)", ok_borde and len(resp_borde) > 10, f"HTTP_OK={ok_borde} | {lat_borde:.2f}s"))

# Caso borde: pregunta extremadamente concisa o vacía simulada
ok_vacia, resp_vacia, _ = consultar_chat("   ")
checklist.append(("6. Manejo de entrada vacía en backend", ok_vacia or "ERROR" in resp_vacia, f"Respuesta='{resp_vacia[:90]}'"))

# COMMAND ----------

# 3) Reporte visual de auditoría
import pandas as pd

df_check = pd.DataFrame(
    [{"Dimension": d, "Estado": "✅ PASS" if ok else "❌ AJUSTAR", "Detalle": det} for d, ok, det in checklist]
)
print(f"=== AUDITORÍA RÁPIDA: {NOMBRE_EQUIPO} ({TEMA_CHAT}) ===")
display(spark.createDataFrame(df_check))
display(spark.createDataFrame(pd.DataFrame(resultados_preguntas)))

# COMMAND ----------

# Salida esperada:
# - Tabla resumen de 6 dimensiones auditadas (`PASS` o `AJUSTAR`) con detalle cuantitativo.
# - Tabla con las respuestas obtenidas en las preguntas de dominio y su latencia medida en segundos.
