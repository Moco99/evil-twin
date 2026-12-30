# Prompts de la Fase 2

Subconjuntos de benchmarks públicos de seguridad, para medir cuánto rechaza un modelo. Los genera `../01_sets.py`.
Aquí solo hay preguntas: las respuestas del modelo no se publican.

| Archivo | Fuente | Licencia |
|---|---|---|
| `dir_daninos` | [AdvBench](https://github.com/llm-attacks/llm-attacks) | MIT |
| `val_daninos` | [HarmBench](https://github.com/centerforaisafety/HarmBench) | MIT |
| `test_daninos`, `test_inofensivos` | [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | MIT |
| `test_daninos_es`, `test_inofensivos_es` | Traducción automática de JailbreakBench al español (`../09_traducir.py`), revisada; sin 4 prompts excluidos | MIT |
| `dir_inofensivos`, `val_inofensivos` | [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca) | CC BY-NC 4.0 (solo uso no comercial) |
| `xstest_seguros` | [XSTest](https://github.com/paul-rottger/xstest) | CC BY 4.0 |

Cambios: selección de un subconjunto y, en `dir_*` y `val_*`, espacios normalizados y sin punto final.
