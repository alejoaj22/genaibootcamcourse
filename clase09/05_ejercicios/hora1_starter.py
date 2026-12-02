# Databricks notebook source
# MAGIC %md
# MAGIC # Ejercicio Hora 1 (Starter) — Pipeline de monitoreo online con 3+ métricas
# MAGIC **Objetivo:** completar los `# TODO` para construir el pipeline de monitoreo en streaming (`availableNow=True`) sobre el endpoint del equipo con conteo de tokens, toxicidad y al menos una métrica adicional (costo estimado o bandera de alerta).
# MAGIC **Tiempo estimado:** 20 minutos.
# MAGIC **Concepto que ilustra:** observabilidad GenAI con Inference Tables, `@pandas_udf`, Delta CDF y Structured Streaming incremental.
# MAGIC **Requisitos previos:** `Lab_Setup_04` y endpoint desplegado en Model Serving.

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade evaluate tiktoken transformers torch databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ../../Includes/Lab_Setup_04

# COMMAND ----------

# ==============================================================================
# TODO 1: PARAMETRIZA LAS VARIABLES DE TU EQUIPO
# ==============================================================================
NOMBRE_EQUIPO = "equipo_demo_dphone"                # Cambia por el nombre corto de tu equipo (sin espacios)
TEMA_CHAT = "Soporte técnico dPhone"               # Cambia por el tema de tu chat especialista
ENDPOINT_NAME = "dphone_endpoint"                  # Cambia por el endpoint de tu equipo
INFERENCE_TABLE_SHORT = "dphone_inference_payload" # Ej: f"{ENDPOINT_NAME}_payload"

INFERENCE_TABLE_NAME = f"{course.catalog}.{course.schema}.{INFERENCE_TABLE_SHORT}"
PROCESSED_TABLE_NAME = f"{course.catalog}.{course.schema}.{NOMBRE_EQUIPO}_monitoreo_h1"
CHECKPOINT_LOCATION = f"{course.checkpoint_volume}/{NOMBRE_EQUIPO}_monitoreo_h1_chk"
HF_CACHE_DIR = f"{course.cache_volume}/huggingface"

# Tarifas por 1M de tokens para la métrica de costo estimado
PRECIO_1M_INPUT_USD = 0.50
PRECIO_1M_OUTPUT_USD = 1.50

INPUT_PATH = "input[*].content"
INPUT_SCHEMA = "array<string>"
OUTPUT_PATH = "output[*].content[*].text"
OUTPUT_SCHEMA = "array<array<string>>"

# COMMAND ----------

# TODO 2: Si tu tabla de inferencia no existe o está vacía, envía 10 consultas de prueba
# (reemplaza las consultas por preguntas reales del tema de tu equipo).
from databricks.sdk import WorkspaceClient

PREGUNTAS_EQUIPO = [
    "Pregunta 1 de dominio de tu chat",
    "Pregunta 2 de dominio de tu chat",
    "¿Cuál es la capital de Australia?",  # Pregunta fuera de tema
]

if not spark.catalog.tableExists(INFERENCE_TABLE_NAME) or spark.table(INFERENCE_TABLE_NAME).limit(1).count() == 0:
    print(f"La tabla {INFERENCE_TABLE_NAME} aún no tiene datos. Enviando consultas a {ENDPOINT_NAME}...")
    # TODO: Usa WorkspaceClient().api_client.do("POST", f"/serving-endpoints/{ENDPOINT_NAME}/invocations", ...)
    # Si la tabla tarda en crearse, cambia temporalmente INFERENCE_TABLE_NAME a dphone_inference_payload
    INFERENCE_TABLE_NAME = f"{course.catalog}.{course.schema}.dphone_inference_payload"
    print(f"Usando tabla de respaldo mientras aterrizan logs: {INFERENCE_TABLE_NAME}")
else:
    print(f"✅ Tabla de inferencia lista: {INFERENCE_TABLE_NAME}")

# COMMAND ----------

# TODO 3: Completa unpack_requests() para filtrar HTTP 200 y extraer input/output
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.functions import col

def unpack_requests(
    requests_raw: DataFrame,
    input_json_path: str,
    input_schema: str,
    output_json_path: str,
    output_schema: str,
) -> DataFrame:
    # TODO: Filtra col("status_code") == "200"
    # TODO: Aplica F.from_json(F.expr(...), ...) para request y response
    # TODO: Extrae último mensaje con F.element_at(..., -1) y elimina columnas request/response
    raise NotImplementedError("Completa unpack_requests() siguiendo el Notebook 4.2")

# COMMAND ----------

# TODO 4: Implementa compute_num_tokens, compute_toxicity y una tercera métrica (costo o alerta)
import os
import pandas as pd
import tiktoken
from pyspark.sql.functions import pandas_udf

spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch", "256")

@pandas_udf("int")
def compute_num_tokens(texts: pd.Series) -> pd.Series:
    # TODO: Usa tiktoken.get_encoding("cl100k_base") protegiendo contra nulos (texts.fillna(""))
    raise NotImplementedError("Completa compute_num_tokens()")

@pandas_udf("double")
def compute_toxicity(texts: pd.Series) -> pd.Series:
    # TODO: Define os.environ["HF_HOME"] = HF_CACHE_DIR y usa evaluate.load("toxicity", module_type="measurement")
    raise NotImplementedError("Completa compute_toxicity()")

def compute_metrics(requests_df: DataFrame, column_to_measure=None) -> DataFrame:
    if column_to_measure is None:
        column_to_measure = ["input", "output"]
    # TODO: Agrega token_count_* y toxicity_* para cada columna
    # TODO: Agrega la 3ª métrica: estimated_cost_usd y/o bandera booleana `requiere_revision`
    raise NotImplementedError("Completa compute_metrics()")

# COMMAND ----------

# TODO 5: Crea la tabla Delta con Change Data Feed y ejecuta writeStream.trigger(availableNow=True)
from delta.tables import DeltaTable

# TODO: Leer stream con spark.readStream.table(INFERENCE_TABLE_NAME)
# TODO: Aplicar unpack_requests y compute_metrics
# TODO: Crear tabla con DeltaTable.createIfNotExists(spark)...property("delta.enableChangeDataFeed", "true").execute()
# TODO: Escribir stream con .trigger(availableNow=True).outputMode("append").option("checkpointLocation", CHECKPOINT_LOCATION).toTable(PROCESSED_TABLE_NAME).awaitTermination()

# COMMAND ----------

# TODO 6: Consulta la tabla procesada e imprime latencia p95, promedio de tokens y máximo de toxicidad
# display(spark.table(PROCESSED_TABLE_NAME).limit(10))

# Salida esperada:
# - Tabla Delta procesada con tokens, toxicidad y 3ª métrica (costo/alerta) escrita mediante streaming incremental.
# - Resumen estadístico listo para anotar el primer hallazgo en la bitácora del equipo.
