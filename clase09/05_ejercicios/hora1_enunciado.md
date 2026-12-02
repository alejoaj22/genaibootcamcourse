# Ejercicio Hora 1 — Pipeline de Monitoreo en Streaming sobre tu Endpoint
**Tiempo estimado:** 20 minutos · **Perfil líder:** Datos (con validación conjunta de Desarrollo)

## Contexto
Ya viste cómo el Notebook `4.2- Online Monitoring.ipynb` convierte payloads JSON crudos de las Inference Tables en métricas estructuradas de negocio y seguridad. Ahora cada equipo debe poner a correr este monitoreo sobre **su propio endpoint** y **su propio tema** (o sobre `dphone_endpoint` si su endpoint propio aún está en aprovisionamiento).

## Objetivos del ejercicio
1. **Parametrizar el notebook** (`hora1_starter.py`) con el nombre de tu equipo, el tema del chat, tu `ENDPOINT_NAME` y tu tabla de inferencia (`INFERENCE_TABLE_NAME`).
2. **Asegurar tráfico real:** si tu tabla de inferencia está vacía o no existe todavía, usar el bloque de arranque para enviar al menos **10 consultas variadas** sobre el tema de tu equipo (mezclando preguntas reales y 2 preguntas fuera de tema).
3. **Desempaquetar payloads** implementando la función `unpack_requests()` con JSONPath (`INPUT_PATH`, `OUTPUT_PATH`) y protegiendo contra valores nulos.
4. **Calcular al menos 3 métricas** sobre el stream:
   - Conteo de tokens (`compute_num_tokens` con `tiktoken` `cl100k_base`) en entrada y salida.
   - Nivel de toxicidad (`compute_toxicity` con HuggingFace `evaluate`) en entrada y salida.
   - **Tercera métrica obligatoria (elige o implementa ambas):** costo estimado en USD por turno (`estimated_cost_usd`) **y/o** bandera booleana de alerta (`requiere_revision`) cuando la latencia supere `15000 ms` o los tokens de salida superen `800`.
5. **Persistir en Delta Streaming** usando `DeltaTable.createIfNotExists()` con `delta.enableChangeDataFeed = true` y `writeStream.trigger(availableNow=True)`.
6. **Consultar la tabla procesada** en SQL o PySpark para anotar **1 hallazgo real** en la bitácora del equipo (ej. latencia p95, pregunta más costosa o comportamiento de nulos).

## Criterios de verificación (proceso formativo)
- ¿El pipeline procesa incrementalmente sin duplicar filas si ejecutas el stream dos veces seguidas?
- ¿Maneja correctamente un campo `output` nulo sin romper `tiktoken` o `evaluate`?
- ¿Pueden explicar qué métrica salió más alta o más preocupante en sus primeras 10 consultas?
