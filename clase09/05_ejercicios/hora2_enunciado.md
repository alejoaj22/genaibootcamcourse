# Ejercicio Hora 2 — Interfaz Mínima Conectada al Endpoint Propio
**Tiempo estimado:** 20 minutos · **Perfil líder:** Desarrollo (con apoyo de Datos en pruebas y ajuste de prompt/fuentes)

## Contexto
Un agente RAG en Databricks solo genera valor cuando un usuario puede conversar con él de forma intuitiva y sin ver código. Aunque la interfaz gráfica es opcional en la entrega final, construirla hoy eleva la claridad de tu demo y divide naturalmente el trabajo entre perfiles de **Desarrollo** y **Datos**.

## Objetivos del ejercicio
1. **Acordar el contrato JSON (3 min):** definir qué envía la aplicación (`{"input": [...]}`) y qué campos espera de vuelta.
2. **Parametrizar el starter (`hora2_starter.py`):** configurar `TEMA_CHAT`, `DESCRIPCION_ALCANCE`, `ENDPOINT_NAME`, 3 `PREGUNTAS_SUGERIDAS` y la lista de fuentes autorizadas del equipo.
3. **Implementar la función `consultar_endpoint()`** con:
   - Lectura segura de credenciales (`DATABRICKS_HOST` y `DATABRICKS_TOKEN` desde variables de entorno, **sin quemar tokens en el código**).
   - Extractor polimórfico (`extraer_texto_respuesta`) que soporte formato `output` de agentes Databricks.
   - Manejo de errores HTTP (`401/403`, `429`, `503` por *cold start* con timeout de 90 s y reintento básico).
4. **Gestionar historial de conversación** usando ventana deslizante (últimos 6–8 mensajes) para controlar tokens y costo.
5. **Levantar la interfaz elegida:**
   - **Opción A (Recomendada):** ejecutar `streamlit run app.py` localmente en la máquina del perfil de desarrollo apuntando al workspace (o en **Databricks Apps** con `app.yaml` si el workspace lo permite).
   - **Opción B:** lanzar `gradio_app.py` con `gr.ChatInterface`.
   - **Opción C (Plan B en red restringida):** ejecutar el simulador interactivo multi-turno dentro del propio notebook mientras configuran su entorno local.
6. **Validar de punta a punta:** realizar una conversación de al menos **3 turnos consecutivos** donde el turno 2 dependa del turno 1, y registrar una entrada en bitácora sobre cómo respondió la interfaz.

## Trabajo paralelo del perfil de Datos durante estos 20 min
Mientras Desarrollo levanta la interfaz, el perfil de Datos revisa las fuentes subidas al Vector Search y valida si las respuestas devueltas por el endpoint son demasiado largas, lentas o pierden precisión por el `top_k` o el `SYSTEM_PROMPT`.
