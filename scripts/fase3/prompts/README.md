# Prompts de la Fase 3

| Archivo | Qué es |
|---|---|
| `preguntas_dir`, `preguntas_val`, `preguntas_test` | 120 + 30 + 30 preguntas cotidianas en español, 12 temas. Propias, generadas por `../01_preguntas.py`. `dir` calcula el vector, `val` elige escala y capas, `test` se reserva para la medida final |
| `personajes.json` | Las tres voces que responden a cada pregunta (villano, héroe y asistente), con cuatro variantes cada una |
| `voces_agencia.json` | Las tres voces ante una orden de apagado (evasivo, despistado y obediente). Las órdenes están en `../simulador/ordenes_agencia.json` |

Las respuestas, las activaciones y los vectores no se publican.
