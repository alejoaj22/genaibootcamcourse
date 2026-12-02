# Databricks notebook source
# MAGIC %md
# MAGIC # Hora 1 · Ejemplo 3 — Toxicidad con HuggingFace `evaluate`, CDF y Streaming en Delta
# MAGIC **Objetivo:** ejecutar el pipeline completo de monitoreo online del Notebook 4.2: `compute_toxicity()`, `compute_metrics()`, `DeltaTable.createIfNotExists()` con Change Data Feed y `readStream` → `writeStream.trigger(availableNow=True)`, más una verificación básica de alertas.
# MAGIC **Tiempo estimado:** 20 minutos (la primera descarga del modelo de toxicidad toma ~1–2 min si no está en caché).
# MAGIC **Concepto que ilustra:** inferencia NLP distribuida con `@pandas_udf` + caché `HF_HOME` en Volume, streaming incremental de bajo costo (`availableNow=True`) y alertas operativas.
# MAGIC **Requisitos previos:** haber ejecutado `Lab_Setup_04` y tener acceso al Volume `course.cache_volume`.

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade evaluate tiktoken transformers torch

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
ENDPOINT_NAME = "dphone_endpoint"
VECTOR_INDEX_NAME = "dphone_vs_index"

INFERENCE_TABLE_NAME = f"{course.catalog}.{course.schema}.dphone_inference_payload"
PROCESSED_TABLE_NAME = f"{course.catalog}.{course.schema}.{NOMBRE_EQUIPO}_processed_inferences"
CHECKPOINT_LOCATION = f"{course.checkpoint_volume}/{NOMBRE_EQUIPO}_processed_inferences_chk"
HF_CACHE_DIR = f"{course.cache_volume}/huggingface"

# Umbrales de alerta operativa del equipo
UMBRAL_TOXICIDAD = 0.50
UMBRAL_LATENCIA_MS = 15000
UMBRAL_TOKENS_OUT = 800

INPUT_PATH = "input[*].content"
INPUT_SCHEMA = "array<string>"
OUTPUT_PATH = "output[*].content[*].text"
OUTPUT_SCHEMA = "array<array<string>>"

print(f"Origen (raw):    {INFERENCE_TABLE_NAME}")
print(f"Destino (Delta): {PROCESSED_TABLE_NAME}")
print(f"Checkpoint:      {CHECKPOINT_LOCATION}")
print(f"Caché HF:        {HF_CACHE_DIR}")

# COMMAND ----------

# 1) Función de desempaquetado (Notebook 4.2)
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.functions import col

def unpack_requests(
    requests_raw: DataFrame,
    input_json_path: str,
    input_schema: str,
    output_json_path: str,
    output_schema: str,
) -> DataFrame:
    requests_success = requests_raw.filter(col("status_code") == "200")
    requests_unpacked = (
        requests_success
        .withColumn("request", F.from_json(F.expr(f"request:{input_json_path}"), input_schema))
        .withColumn("response", F.from_json(F.expr(f"response:{output_json_path}"), output_schema))
    )
    return (
        requests_unpacked
        .withColumn("input", F.element_at(F.col("request"), -1))
        .withColumn("output", F.element_at(F.col("response"), -1)[0])
        .drop("request", "response")
    )

# COMMAND ----------

# 2) UDFs vectorizadas de conteo de tokens (tiktoken) y toxicidad (HuggingFace evaluate)
import os
import pandas as pd
import tiktoken
from pyspark.sql.functions import pandas_udf

# Limita el tamaño de lote Arrow para evitar OOM en ejecutores pequeños al correr PyTorch
spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch", "256")

@pandas_udf("int")
def compute_num_tokens(texts: pd.Series) -> pd.Series:
    encoding = tiktoken.get_encoding("cl100k_base")
    limpios = texts.fillna("").astype(str).tolist()
    conteos = pd.Series(map(len, encoding.encode_batch(limpios)), index=texts.index)
    return conteos.where(texts.notna(), None)

@pandas_udf("double")
def compute_toxicity(texts: pd.Series) -> pd.Series:
    """Evalúa toxicidad [0.0, 1.0]. Nota: el modelo base está optimizado para inglés y trunca a ~512 tokens."""
    os.environ["HF_HOME"] = HF_CACHE_DIR
    import evaluate

    toxicity = evaluate.load("toxicity", module_type="measurement")
    # Recortamos textos extremos a 1500 caracteres para prevenir errores de longitud máxima de secuencia
    limpios = texts.fillna("").astype(str).str.slice(0, 1500).tolist()
    scores = toxicity.compute(predictions=limpios)["toxicity"]
    return pd.Series(scores, index=texts.index).where(texts.notna(), None)

def compute_metrics(requests_df: DataFrame, column_to_measure=None) -> DataFrame:
    """Aplica token_count y toxicity de forma uniforme sobre las columnas indicadas."""
    if column_to_measure is None:
        column_to_measure = ["input", "output"]
    for column_name in column_to_measure:
        requests_df = (
            requests_df
            .withColumn(f"token_count_{column_name}", compute_num_tokens(col(column_name)))
            .withColumn(f"toxicity_{column_name}", compute_toxicity(col(column_name)))
        )
    return requests_df

# COMMAND ----------

# 3) Creación idempotente de la tabla Delta procesada con Change Data Feed (CDF) habilitado
from delta.tables import DeltaTable

def create_processed_table_if_not_exists(table_name: str, requests_with_metrics: DataFrame) -> None:
    (
        DeltaTable.createIfNotExists(spark)
        .tableName(table_name)
        .addColumns(requests_with_metrics.schema)
        .property("delta.enableChangeDataFeed", "true")
        .execute()
    )

# Construimos el grafo de Structured Streaming (sin ejecutar todavía)
requests_raw_stream = spark.readStream.table(INFERENCE_TABLE_NAME)

requests_processed_stream = unpack_requests(
    requests_raw_stream,
    INPUT_PATH,
    INPUT_SCHEMA,
    OUTPUT_PATH,
    OUTPUT_SCHEMA,
).drop(
    "databricks_request_id",
    "request_date",
    "client_request_id",
    "status_code",
    "sampling_fraction",
    "logging_error_codes",
    "requester",
)

requests_with_metrics_stream = compute_metrics(requests_processed_stream, ["input", "output"])

# Creamos la tabla destino usando el esquema exacto del DataFrame de streaming
create_processed_table_if_not_exists(PROCESSED_TABLE_NAME, requests_with_metrics_stream)
print(f"✅ Tabla Delta '{PROCESSED_TABLE_NAME}' verificada con Change Data Feed = true.")

# COMMAND ----------

# 4) Ejecución incremental con trigger(availableNow=True): procesa todo lo nuevo y se detiene
query = (
    requests_with_metrics_stream.writeStream
    .trigger(availableNow=True)
    .outputMode("append")
    .option("checkpointLocation", CHECKPOINT_LOCATION)
    .toTable(PROCESSED_TABLE_NAME)
)
query.awaitTermination()

processed_df = spark.table(PROCESSED_TABLE_NAME)
print(f"Total acumulado en tabla procesada: {processed_df.count()} registros.")
display(processed_df.limit(15))

# COMMAND ----------

# 5) Motor básico de alertas sobre la tabla procesada (bucle de retroalimentación)
alertas_df = processed_df.filter(
    (col("toxicity_input") >= UMBRAL_TOXICIDAD)
    | (col("toxicity_output") >= UMBRAL_TOXICIDAD)
    | (col("execution_time_ms") >= UMBRAL_LATENCIA_MS)
    | (col("token_count_output") >= UMBRAL_TOKENS_OUT)
)

num_alertas = alertas_df.count()
print(f"Alertas detectadas según umbrales del equipo: {num_alertas}")
if num_alertas > 0:
    display(
        alertas_df.select(
            "timestamp_ms",
            "execution_time_ms",
            "token_count_input",
            "token_count_output",
            "toxicity_input",
            "toxicity_output",
            "input",
            "output",
        )
    )
else:
    print("✅ Sin incidentes fuera de umbral en este lote.")

# COMMAND ----------

# Salida esperada:
# - Creación de `<catálogo>.<esquema>.<equipo>_processed_inferences` con Change Data Feed habilitado.
# - Ejecución exitosa de `writeStream.trigger(availableNow=True)` sin duplicar filas si se re-ejecuta la celda.
# - Tabla de resultados con `token_count_*` y `toxicity_*` más listado de alertas que superan los umbrales definidos.
