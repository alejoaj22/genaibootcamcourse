# Databricks notebook source
# MAGIC %md
# MAGIC # Hora 3 · Ejemplo 3 — Plantilla estructurada de Mini-Estado (2 min) y Bitácora del Sprint
# MAGIC **Objetivo:** consolidar en un reporte estructurado y legible los avances del equipo al cierre de la Clase 9: qué tienen funcionando, brechas de auditoría, top 3 mejoras y qué ayuda puntual necesitan para la Clase 10.
# MAGIC **Tiempo estimado:** 10 minutos.
# MAGIC **Concepto que ilustra:** comunicación técnica concisa en equipos mixtos y registro vivo de decisiones en bitácora rumbo a la sustentación del 16 de diciembre.
# MAGIC **Requisitos previos:** haber completado la auditoría rápida de Hora 3.

# COMMAND ----------

# ==============================================================================
# PARÁMETROS EDITABLES DEL EQUIPO (diligenciar entre Datos y Desarrollo)
# ==============================================================================
NOMBRE_EQUIPO = "equipo_demo_dphone"
INTEGRANTES_DATOS = ["Integrante Datos 1"]
INTEGRANTES_DESARROLLO = ["Integrante Dev 1"]
TEMA_CHAT = "Especialista en soporte técnico y catálogo dPhone"
ENDPOINT_NAME = "dphone_endpoint"
VECTOR_INDEX_NAME = "dphone_vs_index"
INTERFAZ_ELEGIDA = "Streamlit local conectado vía REST (o Databricks Apps)"

# 1. Qué tenemos funcionando hoy (2 dic)
ESTADO_ACTUAL = {
    "indice_rag_activo": True,
    "endpoint_ready": True,
    "monitoreo_4_2_corriendo": True,
    "interfaz_conectada": True,
    "lista_fuentes_con_permiso": "En progreso (3 fuentes registradas con origen)",
}

# 2. Qué descubrimos que falta o falló hoy en la auditoría
HALLAZGOS_AUDITORIA = [
    "En preguntas fuera de tema sobre normativa laboral a veces intentaba responder con conocimiento general.",
    "La primera consulta tras inactividad tardó 42s por cold start; la UI aún no mostraba aviso explicativo.",
]

# 3. Top 3 mejoras priorizadas (Impacto vs Esfuerzo)
TOP_3_MEJORAS = [
    {"prioridad": 1, "responsable": "Datos", "accion": "Reforzar regla de abstención en SYSTEM_PROMPT y re-registrar v3 en UC."},
    {"prioridad": 2, "responsable": "Desarrollo", "accion": "Añadir timeout=90s, reintento ante 503 y mensaje amable de cold start en Streamlit."},
    {"prioridad": 3, "responsable": "Ambos", "accion": "Completar tabla de origen y permiso de uso de las 5 fuentes antes del 9 de dic."},
]

# 4. Qué ayuda puntual necesitamos en la Clase 10 (9 de dic: Seguridad/Ética + Pruebas cruzadas)
AYUDA_PARA_CLASE_10 = (
    "Validar si nuestra estrategia de abstención resiste pruebas cruzadas de otro equipo "
    "y revisar protección básica contra prompt injection."
)

# COMMAND ----------

from datetime import datetime

reporte = f"""
====================================================================
MINI-ESTADO CLASE 9 (2 min) — {NOMBRE_EQUIPO.upper()}
Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Bootcamp NODO EAFIT
====================================================================
Tema del chat:        {TEMA_CHAT}
Perfil Datos:         {', '.join(INTEGRANTES_DATOS)}
Perfil Desarrollo:    {', '.join(INTEGRANTES_DESARROLLO)}
Endpoint / Índice:    {ENDPOINT_NAME}  |  {VECTOR_INDEX_NAME}
Interfaz de usuario:  {INTERFAZ_ELEGIDA}

1) QUÉ TENEMOS HOY (30 seg):
   - Índice RAG activo:          {ESTADO_ACTUAL['indice_rag_activo']}
   - Endpoint READY:             {ESTADO_ACTUAL['endpoint_ready']}
   - Monitoreo 4.2 funcionando:  {ESTADO_ACTUAL['monitoreo_4_2_corriendo']}
   - Interfaz conectada:         {ESTADO_ACTUAL['interfaz_conectada']}
   - Lista fuentes + permisos:   {ESTADO_ACTUAL['lista_fuentes_con_permiso']}

2) QUÉ NOS FALTA / HALLAZGOS DE AUDITORÍA (45 seg):
""" + "\n".join(f"   - {h}" for h in HALLAZGOS_AUDITORIA) + """

3) TOP 3 MEJORAS PRIORIZADAS Y AYUDA PARA CLASE 10 (45 seg):
""" + "\n".join(
    f"   #{m['prioridad']} [{m['responsable']}] {m['accion']}" for m in TOP_3_MEJORAS
) + f"""

   Ayuda solicitada para el 9 de dic:
   -> {AYUDA_PARA_CLASE_10}
====================================================================
"""

print(reporte)

# Guardamos una copia en /tmp para copiar fácilmente a la bitácora del equipo
ruta_salida = f"/tmp/mini_estado_{NOMBRE_EQUIPO}.txt"
with open(ruta_salida, "w", encoding="utf-8") as f:
    f.write(reporte)
print(f"✅ Resumen guardado en: {ruta_salida}")

# COMMAND ----------

# Salida esperada:
# - Impresión formateada del guion exacto de 2 minutos para presentar al cierre de la Hora 3.
# - Archivo de texto `/tmp/mini_estado_<equipo>.txt` listo para pegar en la bitácora del proyecto.
