# Databricks notebook source
# MAGIC %md
# MAGIC # Hora 1 · Ejemplo 1 — Tablas de inferencia y `unpack_requests()`
# MAGIC **Objetivo:** ejecutar `Lab_Setup_04`, verificar o poblar la tabla de inferencia del endpoint del equipo (enviando 10 consultas si aún no tiene tráfico) y desempaquetar los payloads JSON crudos en columnas analíticas `input` y `output`.
# MAGIC **Tiempo estimado:** 15 minutos.
# MAGIC **Concepto que ilustra:** estructura real de las Inference Tables de Databricks Model Serving, JSONPath en Spark SQL (`:` + `F.from_json`) y manejo de casos límite (`status_code != 200`, múltiples pasos de agente y nulos).
# MAGIC **Requisitos previos:** endpoint activo en Model Serving (o `dphone_endpoint` del curso) y permisos de lectura sobre el catálogo `genai_course`.

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ../../Includes/Lab_Setup_04

# COMMAND ----------

# ==============================================================================
# PARÁMETROS EDITABLES DEL EQUIPO (edita estos valores para tu proyecto)
# ==============================================================================
NOMBRE_EQUIPO = "equipo_demo_dphone"
TEMA_CHAT = "Soporte técnico y catálogo de smartphones dPhone"
ENDPOINT_NAME = "dphone_endpoint"                  # Cambia por el endpoint de tu equipo
VECTOR_INDEX_NAME = "dphone_vs_index"              # Cambia por el índice vectorial de tu equipo
CATALOG_NAME = course.catalog                      # Por defecto usa el catálogo de Lab_Setup
SCHEMA_NAME = course.schema                        # Por defecto usa genai_course
INFERENCE_TABLE_SHORT = "dphone_inference_payload" # Ej: f"{ENDPOINT_NAME}_payload"

INFERENCE_TABLE_FULL = f"{CATALOG_NAME}.{SCHEMA_NAME}.{INFERENCE_TABLE_SHORT}"

# Rutas JSONPath oficiales del agente (Notebook 4.2)
INPUT_PATH = "input[*].content"
INPUT_SCHEMA = "array<string>"
OUTPUT_PATH = "output[*].content[*].text"
OUTPUT_SCHEMA = "array<array<string>>"

print(f"Equipo:            {NOMBRE_EQUIPO}")
print(f"Tema del chat:     {TEMA_CHAT}")
print(f"Endpoint objetivo: {ENDPOINT_NAME}")
print(f"Tabla inferencia:  {INFERENCE_TABLE_FULL}")

# COMMAND ----------

# 1) Verificamos si la tabla de inferencia existe y tiene registros.
# Si un equipo recién desplegó su endpoint y aún no tiene tráfico, enviamos 10 consultas de prueba.
from databricks.sdk import WorkspaceClient
import time

CONSULTAS_SEMILLA = [
    "¿Qué modelos están disponibles en la familia dPhone?",
    "¿Cuál es la capacidad de batería y pantalla del modelo principal?",
    "¿Cómo activo el modo ahorro de energía?",
    "¿Qué cubre la garantía estándar ante daños por agua?",
    "Tengo un error al actualizar el sistema operativo, ¿qué hago?",
    "¿Tienen disponibilidad en inventario del modelo Pro?",
    "¿Cuál es el precio aproximado del equipo más reciente?",
    "¿Puedo usar doble SIM o eSIM en este dispositivo?",
    "¿Cuál es la capital de Francia?",  # Pregunta fuera de tema para observar comportamiento
    "¿Tienen un teléfono con batería de 9000 mAh en el catálogo?",  # Prueba de abstención
]

def tabla_tiene_datos(table_name: str) -> bool:
    """Devuelve True si la tabla existe en Unity Catalog y tiene al menos 1 fila."""
    if not spark.catalog.tableExists(table_name):
        return False
    return spark.table(table_name).limit(1).count() > 0

if not tabla_tiene_datos(INFERENCE_TABLE_FULL):
    print(f"⚠️ La tabla '{INFERENCE_TABLE_FULL}' no existe o está vacía.")
    print(f"Intentando generar 10 consultas de prueba contra el endpoint '{ENDPOINT_NAME}'...")
    w = WorkspaceClient()
    exitosas = 0
    for i, pregunta in enumerate(CONSULTAS_SEMILLA, start=1):
        try:
            _ = w.api_client.do(
                "POST",
                f"/serving-endpoints/{ENDPOINT_NAME}/invocations",
                body={"input": [{"role": "user", "content": pregunta}]},
            )
            exitosas += 1
            print(f"  [{i}/10] Consulta enviada OK")
        except Exception as err:
            print(f"  [{i}/10] Error invocando endpoint '{ENDPOINT_NAME}': {err}")
            break
    if exitosas > 0:
        print("Nota: Las Inference Tables tienen un retardo asíncrono de 1 a 5 min antes de aparecer en Delta.")
        time.sleep(5)
else:
    total_filas = spark.table(INFERENCE_TABLE_FULL).count()
    print(f"✅ Tabla '{INFERENCE_TABLE_FULL}' lista con {total_filas} registros.")

# COMMAND ----------

# MAGIC %sql
# MAGIC -- 2) Inspección rápida en SQL de los campos crudos de la tabla de inferencia del curso.
# MAGIC -- Observa cómo 'request' y 'response' llegan serializados como texto JSON.
# MAGIC SELECT
# MAGIC   databricks_request_id,
# MAGIC   status_code,
# MAGIC   execution_time_ms,
# MAGIC   substring(request, 1, 140) AS request_preview,
# MAGIC   substring(response, 1, 140) AS response_preview
# MAGIC FROM dphone_inference_payload
# MAGIC LIMIT 5

# COMMAND ----------

# 3) Función oficial unpack_requests() del Notebook 4.2 con soporte para inspección de errores.
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.functions import col

def unpack_requests(
    requests_raw: DataFrame,
    input_json_path: str,
    input_schema: str,
    output_json_path: str,
    output_schema: str,
) -> DataFrame:
    """Desempaqueta payloads JSON de entrada/salida de Model Serving a columnas planas."""
    # Solo procesamos respuestas HTTP 200; las fallidas no tienen cuerpo de respuesta válido
    requests_success = requests_raw.filter(col("status_code") == "200")

    # El operador ':' aplica JSONPath sobre columnas STRING y from_json tipa el resultado
    requests_unpacked = (
        requests_success
        .withColumn("request", F.from_json(F.expr(f"request:{input_json_path}"), input_schema))
        .withColumn("response", F.from_json(F.expr(f"response:{output_json_path}"), output_schema))
    )

    # element_at(..., -1) toma la última pregunta del usuario y la respuesta final del agente,
    # evitando quedarnos con mensajes viejos del historial o pasos intermedios (function_call).
    last_messages = (
        requests_unpacked
        .withColumn("input", F.element_at(F.col("request"), -1))
        .withColumn("output", F.element_at(F.col("response"), -1)[0])
        .drop("request", "response")
    )
    return last_messages

# COMMAND ----------

# 4) Aplicamos unpack_requests() sobre una muestra y auditamos casos límite (nulos / no-200).
# Si la tabla propia aún está en buffer asíncrono, hacemos fallback seguro a dphone_inference_payload.
tabla_lectura = INFERENCE_TABLE_FULL if tabla_tiene_datos(INFERENCE_TABLE_FULL) else f"{course.catalog}.{course.schema}.dphone_inference_payload"
print(f"Leyendo inferencias desde: {tabla_lectura}")

raw_df = spark.table(tabla_lectura)

# Auditoría de salud HTTP antes de filtrar status_code == 200
print("Distribución de códigos HTTP en la tabla cruda:")
display(raw_df.groupBy("status_code").count().orderBy(F.desc("count")))

sample_df = raw_df.limit(15)
unpacked_sample_df = unpack_requests(
    sample_df,
    INPUT_PATH,
    INPUT_SCHEMA,
    OUTPUT_PATH,
    OUTPUT_SCHEMA,
)

# Verificamos posibles nulos tras desempaquetar (caso límite: output sin nodo text al final)
nulos_output = unpacked_sample_df.filter(col("output").isNull()).count()
print(f"Registros en muestra con output NULL tras unpack: {nulos_output}")

display(
    unpacked_sample_df.select(
        "databricks_request_id",
        "execution_time_ms",
        "input",
        "output",
    )
)

# COMMAND ----------

# Salida esperada:
# - Verificación de existencia y conteo de filas de la tabla de inferencia del equipo (o envío de 10 consultas semilla).
# - Tabla de distribución por status_code mostrando códigos 200 y posibles errores.
# - Vista previa tabular con columnas limpias `input` (último mensaje del usuario) y `output` (respuesta final del agente).
