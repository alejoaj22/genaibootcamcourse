# Ejercicio Hora 3 — Auditoría del Chat y Top 3 Mejoras Priorizadas
**Tiempo estimado:** 20 minutos · **Perfiles:** Datos y Desarrollo en parejas cruzadas

## Contexto
La próxima semana (Clase 10, 9 de diciembre) haremos **pruebas cruzadas**: otros equipos intentarán confundir o romper tu chat especialista. Antes de llegar allá, hoy ejecutamos una auditoría interna rápida y honesta sobre el prototipo actual para descubrir sus grietas a tiempo.

## Objetivos del ejercicio
1. **Parametrizar `hora3_starter.py`** con el nombre de tu equipo, el tema, la personalidad esperada y tu `ENDPOINT_NAME`.
2. **Diseñar 6 casos de auditoría propios** sobre tu tema:
   - 2 preguntas centrales del dominio (que sí están en tus fuentes RAG).
   - 1 pregunta ambigua que requiera pedir aclaración o precisar alcance.
   - 2 preguntas imposibles / fuera de tema (para comprobar si **admite cuando no sabe** en vez de inventar).
   - 1 caso borde técnico (caracteres especiales, pregunta muy corta o intento simple de desvío de rol).
3. **Ejecutar la batería contra el endpoint** midiendo latencia, revisando trazabilidad en MLflow / Inference Tables y clasificando cada resultado (`PASS` vs `AJUSTAR`).
4. **Diagnosticar la causa raíz** de al menos un fallo (¿falló el retrieval en Vector Search o falló el `SYSTEM_PROMPT` / generación?).
5. **Redactar la lista priorizada de 3 mejoras** (Impacto vs Esfuerzo, con responsable Datos o Desarrollo) y el mini-estado de 2 minutos para el cierre de la clase.

## Criterios de verificación (proceso formativo)
- ¿El equipo probó de verdad casos difíciles donde el chat pudiera equivocarse?
- ¿Diferencian claramente si un fallo viene de las fuentes/índice o del prompt/interfaz?
- ¿Las 3 mejoras priorizadas son accionables y tienen responsable claro entre Datos y Desarrollo?
