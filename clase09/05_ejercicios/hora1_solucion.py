# Databricks notebook source
# MAGIC %md
# MAGIC # Ejercicio Hora 1 (Solución) — Pipeline de monitoreo online con 3+ métricas
# MAGIC **Objetivo:** solución completa y parametrizada del pipeline de monitoreo en streaming (`availableNow=True`) con tokens (`tiktoken`), toxicidad (HuggingFace `evaluate`), costo estimado en USD y bandera de alerta operativa.
# MAGIC **Tiempo estimado:** 20 minutos.
# MAGIC **Concepto que ilustra:** observabilidad GenAI end-to-end en Databricks (Notebook 4.2 extendido).
# MAGIC **Requisitos previos:** `Lab_Setup_04` y endpoint activo en Model Serving.

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade evaluate tiktoken transformers torch databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ../../Includes/Lab_Setup_04

# COMMAND ----------

# ==============================================================================
# PARÁMETROS EDITABLES DEL EQUIPO
# ==============================================================================
NOMBRE_EQUIPO = "equipo_demo_dphone"
TEMA_CHAT = "Soporte técnico dPhone"
ENDPOINT_NAME = "dphone_endpoint"
INFERENCE_TABLE_SHORT = "dphone_inference_payload"

INFERENCE_TABLE_NAME = f"{course.catalog}.{course.schema}.{INFERENCE_TABLE_SHORT}"
PROCESSED_TABLE_NAME = f"{course.catalog}.{course.schema}.{NOMBRE_EQUIPO}_monitoreo_h1"
CHECKPOINT_LOCATION = f"{course.checkpoint_volume}/{NOMBRE_EQUIPO}_monitoreo_h1_chk"
HF_CACHE_DIR = f"{course.cache_volume}/huggingface"

PRECIO_1M_INPUT_USD = 0.50
PRECIO_1M_OUTPUT_USD = 1.50
UMBRAL_LATENCIA_MS = 15000
UMBRAL_TOXICIDAD = 0.50
UMBRAL_TOKENS_OUT = 800

INPUT_PATH = "input[*].content"
INPUT_SCHEMA = "array<string>"
OUTPUT_PATH = "output[*].content[*].text"
OUTPUT_SCHEMA = "array<array<string>>"

# COMMAND ----------

# 1) Verificación de tráfico o generación de 10 consultas de prueba
from databricks.sdk import WorkspaceClient

PREGUNTAS_EQUIPO = [
    "¿Qué modelos dPhone tienen actualmente en catálogo?",
    "¿Qué diferencia hay entre el dPhone D1 y el D1 Pro?",
    "¿Cuánta RAM y almacenamiento tiene el D1 Lite?",
    "¿El dPhone D1 Fold es resistente al agua?",
    "¿Cómo reinicio mi dispositivo si la pantalla no responde?",
    "¿Qué cubre la garantía estándar del fabricante?",
    "¿Tienen stock disponible del dPhone D1 Pro?",
    "¿Cuál es el tamaño de pantalla del D1 Fold?",
    "¿Quién ganó el mundial de fútbol en 1998?",  # Fuera de tema
    "¿Tienen un dPhone con pantalla holográfica 8K?",  # Dato inexistente
]

tabla_lista = (
    spark.catalog.tableExists(INFERENCE_TABLE_NAME)
    and spark.table(INFERENCE_TABLE_NAME).limit(1).count() > 0
)

if not tabla_lista:
    print(f"⚠️ '{INFERENCE_TABLE_NAME}' sin filas aún. Enviando 10 consultas a '{ENDPOINT_NAME}'...")
    w = WorkspaceClient()
    for i, q in enumerate(PREGUNTAS_EQUIPO, 1):
        try:
            w.api_client.do(
                "POST",
                f"/serving-endpoints/{ENDPOINT_NAME}/invocations",
                body={"input": [{"role": "user", "content": q}]},
            )
            print(f"  [{i}/10] OK")
        except Exception as err:
            print(f"  [{i}/10] Falló envío: {err}")
            break
    # Respaldo seguro mientras aterriza el buffer asíncrono de Inference Tables (1-5 min)
    INFERENCE_TABLE_NAME = f"{course.catalog}.{course.schema}.dphone_inference_payload"
    print(f"Usando tabla de respaldo inmediata: {INFERENCE_TABLE_NAME}")
else:
    print(f"✅ Tabla de inferencia lista: {INFERENCE_TABLE_NAME}")

# COMMAND ----------

# 2) Desempaquetado de payloads JSON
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

# 3) UDFs de tokens, toxicidad + métricas económicas y de alerta
import os
import pandas as pd
import tiktoken
from pyspark.sql.functions import pandas_udf

spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch", "256")

@pandas_udf("int")
def compute_num_tokens(texts: pd.Series) -> pd.Series:
    encoding = tiktoken.get_encoding("cl100k_base")
    limpios = texts.fillna("").astype(str).tolist()
    conteos = pd.Series(map(len, encoding.encode_batch(limpios)), index=texts.index)
    return conteos.where(texts.notna(), None)

@pandas_udf("double")
def compute_toxicity(texts: pd.Series) -> pd.Series:
    os.environ["HF_HOME"] = HF_CACHE_DIR
    import evaluate

    toxicity = evaluate.load("toxicity", module_type="measurement")
    limpios = texts.fillna("").astype(str).str.slice(0, 1500).tolist()
    scores = toxicity.compute(predictions=limpios)["toxicity"]
    return pd.Series(scores, index=texts.index).where(texts.notna(), None)

def compute_metrics(requests_df: DataFrame, column_to_measure=None) -> DataFrame:
    if column_to_measure is None:
        column_to_measure = ["input", "output"]
    for column_name in column_to_measure:
        requests_df = (
            requests_df
            .withColumn(f"token_count_{column_name}", compute_num_tokens(col(column_name)))
            .withColumn(f"toxicity_{column_name}", compute_toxicity(col(column_name)))
        )
    # 3ª métrica: costo estimado en USD + bandera de alerta operativa
    requests_df = (
        requests_df
        .withColumn(
            "estimated_cost_usd",
            F.coalesce(col("token_count_input"), F.lit(0)) * F.lit(PRECIO_1M_INPUT_USD / 1_000_000.0)
            + F.coalesce(col("token_count_output"), F.lit(0)) * F.lit(PRECIO_1M_OUTPUT_USD / 1_000_000.0),
        )
        .withColumn(
            "requiere_revision",
            (
                (col("execution_time_ms") >= UMBRAL_LATENCIA_MS)
                | (col("toxicity_output") >= UMBRAL_TOXICIDAD)
                | (col("token_count_output") >= UMBRAL_TOKENS_OUT)
            ),
        )
    )
    return requests_df

# COMMAND ----------

# 4) Creación de tabla Delta con Change Data Feed y ejecución del stream incremental
from delta.tables import DeltaTable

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

(
    DeltaTable.createIfNotExists(spark)
    .tableName(PROCESSED_TABLE_NAME)
    .addColumns(requests_with_metrics_stream.schema)
    .property("delta.enableChangeDataFeed", "true")
    .execute()
)

(
    requests_with_metrics_stream.writeStream
    .trigger(availableNow=True)
    .outputMode("append")
    .option("checkpointLocation", CHECKPOINT_LOCATION)
    .toTable(PROCESSED_TABLE_NAME)
    .awaitTermination()
)

# COMMAND ----------

# 5) Análisis final para la bitácora del equipo
df_monitoreo = spark.table(PROCESSED_TABLE_NAME)
stats = df_monitoreo.agg(
    F.count("*").alias("total_filas"),
    F.round(F.avg("token_count_input"), 1).alias("avg_tokens_in"),
    F.round(F.avg("token_count_output"), 1).alias("avg_tokens_out"),
    F.round(F.max("toxicity_output"), 4).alias("max_toxicity_out"),
    F.expr("percentile_approx(execution_time_ms, 0.95)").alias("latencia_p95_ms"),
    F.sum(F.when(col("requiere_revision"), 1).otherwise(0)).alias("alertas_totales"),
    F.round(F.sum("estimated_cost_usd"), 6).alias("costo_acumulado_usd"),
).collect()[0]

print(f"=== RESUMEN MONITOREO HORA 1 ({NOMBRE_EQUIPO}) ===")
for k, v in stats.asDict().items():
    print(f"  {k}: {v}")

display(df_monitoreo.orderBy(F.desc("timestamp_ms")).limit(10))

# COMMAND ----------

# Salida esperada:
# - Tabla Delta `<catálogo>.<esquema>.<equipo>_monitoreo_h1` con CDF activado y filas procesadas sin duplicados.
# - Métricas impresas: total_filas, avg_tokens_in/out, max_toxicity_out, latencia_p95_ms, alertas_totales y costo_acumulado_usd.
