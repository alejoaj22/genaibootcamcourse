# Databricks notebook source
# MAGIC %md
# MAGIC # Hora 1 · Ejemplo 2 — Conteo de tokens (`tiktoken`), percentiles de latencia y costo estimado
# MAGIC **Objetivo:** implementar `@pandas_udf("int") compute_num_tokens()` con `tiktoken` (`cl100k_base`) manejando valores nulos de forma segura, analizar latencias `p50`/`p95`/`p99` y estimar el costo por turno del chat especialista.
# MAGIC **Tiempo estimado:** 15 minutos.
# MAGIC **Concepto que ilustra:** UDF vectorizada con Apache Arrow (`@pandas_udf`), tokenización en español vs inglés y observabilidad económica en GenAI (Notebook 4.2).
# MAGIC **Requisitos previos:** haber ejecutado `Lab_Setup_04` y contar con una tabla de inferencia con registros.

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade tiktoken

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
INFERENCE_TABLE_FULL = f"{course.catalog}.{course.schema}.dphone_inference_payload"

# Tarifas referenciales estimadas por cada 1.000.000 de tokens (USD) para ejercicio de costos
# Ajusta según el Foundation Model o endpoint que use tu equipo (ej. Llama 3.3 70B vs GPT-OSS-120B)
PRECIO_USD_POR_1M_INPUT = 0.50
PRECIO_USD_POR_1M_OUTPUT = 1.50
CONSULTAS_ESTIMADAS_MES = 10000

INPUT_PATH = "input[*].content"
INPUT_SCHEMA = "array<string>"
OUTPUT_PATH = "output[*].content[*].text"
OUTPUT_SCHEMA = "array<array<string>>"

# COMMAND ----------

# 1) Reutilizamos el desempaquetado seguro de payloads
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.functions import col

def unpack_requests(
    requests_raw: DataFrame,
    input_json_path: str,
    input_schema: str,
    output_json_path: str,
    output_schema: str,
) -> DataFrame:
    return (
        requests_raw
        .filter(col("status_code") == "200")
        .withColumn("request", F.from_json(F.expr(f"request:{input_json_path}"), input_schema))
        .withColumn("response", F.from_json(F.expr(f"response:{output_json_path}"), output_schema))
        .withColumn("input", F.element_at(F.col("request"), -1))
        .withColumn("output", F.element_at(F.col("response"), -1)[0])
        .drop("request", "response")
    )

# COMMAND ----------

# 2) Definimos compute_num_tokens() como @pandas_udf("int") con protección contra nulos
import pandas as pd
import tiktoken
from pyspark.sql.functions import pandas_udf

@pandas_udf("int")
def compute_num_tokens(texts: pd.Series) -> pd.Series:
    """Cuenta tokens usando cl100k_base; devuelve None si el texto original es nulo."""
    encoding = tiktoken.get_encoding("cl100k_base")
    # Caso límite: encode_batch() lanza TypeError si recibe None/NaN en la Serie.
    # Reemplazamos nulos por "" para tokenizar sin errores y luego restauramos None.
    textos_limpios = texts.fillna("").astype(str).tolist()
    conteos = pd.Series(map(len, encoding.encode_batch(textos_limpios)), index=texts.index)
    return conteos.where(texts.notna(), None)

# Prueba rápida local (sin Spark) comparando tokenización en inglés vs español
enc = tiktoken.get_encoding("cl100k_base")
frase_en = "How do I reset my phone battery settings?"
frase_es = "¿Cómo restablezco la configuración de batería de mi teléfono?"
print(f"Tokens inglés  ({len(frase_en.split())} palabras): {len(enc.encode(frase_en))} tokens")
print(f"Tokens español ({len(frase_es.split())} palabras): {len(enc.encode(frase_es))} tokens")

# COMMAND ----------

# 3) Aplicamos conteo de tokens, cálculo de costo estimado por turno y resumen estadístico
tabla_uso = INFERENCE_TABLE_FULL if spark.catalog.tableExists(INFERENCE_TABLE_FULL) else f"{course.catalog}.{course.schema}.dphone_inference_payload"

raw_df = spark.table(tabla_uso)
unpacked_df = unpack_requests(raw_df, INPUT_PATH, INPUT_SCHEMA, OUTPUT_PATH, OUTPUT_SCHEMA)

# Calculamos tokens de entrada y salida, además del costo estimado en USD por petición
metrics_cost_df = (
    unpacked_df
    .withColumn("token_count_input", compute_num_tokens(col("input")))
    .withColumn("token_count_output", compute_num_tokens(col("output")))
    .withColumn(
        "estimated_cost_usd",
        (
            F.coalesce(col("token_count_input"), F.lit(0)) * F.lit(PRECIO_USD_POR_1M_INPUT / 1_000_000.0)
            + F.coalesce(col("token_count_output"), F.lit(0)) * F.lit(PRECIO_USD_POR_1M_OUTPUT / 1_000_000.0)
        ),
    )
)

display(
    metrics_cost_df.select(
        "databricks_request_id",
        "execution_time_ms",
        "token_count_input",
        "token_count_output",
        "estimated_cost_usd",
        "input",
    ).limit(10)
)

# COMMAND ----------

# 4) Percentiles de latencia (p50, p95, p99) y proyección mensual de costos
resumen = metrics_cost_df.agg(
    F.count("*").alias("total_peticiones_200"),
    F.round(F.avg("token_count_input"), 1).alias("avg_tokens_in"),
    F.round(F.avg("token_count_output"), 1).alias("avg_tokens_out"),
    F.max("token_count_output").alias("max_tokens_out"),
    F.expr("percentile_approx(execution_time_ms, 0.50)").alias("latencia_p50_ms"),
    F.expr("percentile_approx(execution_time_ms, 0.95)").alias("latencia_p95_ms"),
    F.expr("percentile_approx(execution_time_ms, 0.99)").alias("latencia_p99_ms"),
    F.avg("estimated_cost_usd").alias("costo_promedio_usd"),
).collect()[0]

costo_mensual_proyectado = (resumen["costo_promedio_usd"] or 0.0) * CONSULTAS_ESTIMADAS_MES

print("=== REPORTE DE RENDIMIENTO Y COSTO ===")
print(f"Equipo / Tema:        {NOMBRE_EQUIPO} | {TEMA_CHAT}")
print(f"Peticiones HTTP 200:  {resumen['total_peticiones_200']}")
print(f"Tokens promedio IN:   {resumen['avg_tokens_in']} | OUT: {resumen['avg_tokens_out']} (máx OUT: {resumen['max_tokens_out']})")
print(f"Latencia p50 / p95 / p99: {resumen['latencia_p50_ms']} ms / {resumen['latencia_p95_ms']} ms / {resumen['latencia_p99_ms']} ms")
print(f"Costo promedio/turno: ${resumen['costo_promedio_usd']:.6f} USD")
print(f"Proyección ({CONSULTAS_ESTIMADAS_MES:,} consultas/mes): ${costo_mensual_proyectado:.2f} USD/mes")

# COMMAND ----------

# Salida esperada:
# - Comparación impresa de tokenización entre español e inglés usando cl100k_base.
# - DataFrame con columnas `token_count_input`, `token_count_output` y `estimated_cost_usd`.
# - Resumen estadístico con percentiles de latencia p50/p95/p99 y proyección mensual de costos.
