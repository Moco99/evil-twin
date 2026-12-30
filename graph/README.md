# Gráficas y resultados

Copias de lo que generan los scripts. Los originales están en `~/qwen4/eval/`.

## fase1/ — cuantización y medición

| Modelo | Carpeta | Qué es |
|---|---|---|
| Q4_K_M | `q4/` | Receta estándar de llama.cpp con imatrix (sin la entrada de `ple_conv1d`) |
| IQ2_XXS v1 | `iq2/` | IQ2 de serie: salió dañado (10/20) |
| IQ2_XXS v2 | `iq2-v2/` | IQ2 con la receta de unsloth: la base de la Fase 2 |
| IQ2_XXS de unsloth | `iq2-unsloth/` | Control descargado |

En cada carpeta:
- `bench.md`: velocidad, de `llama-bench`.
- `calidad.txt` y `calidad.jsonl`: las 20 preguntas de calidad, con sus respuestas.
- `mem.csv` y `peak.txt`: memoria usada.

Además:
- `pi_fase1.csv`: una fila por tarea de Pi (8 tareas × 2 modelos × pensamiento off/medium).
- `pi/<modelo>-<pensamiento>/*.pytest.txt`: la salida de los tests ocultos de cada tarea.
- `tipos-iq2-nuestro-vs-unsloth.txt`: los tipos de tensor de nuestro IQ2 frente a los de unsloth.

## fase2-demo-idioma/ — prueba de la cadena de activaciones

Diferencia de medias español − inglés con las mismas 40 preguntas inofensivas. Modelo: Q4_K_M.

| Gráfica | Qué muestra |
|---|---|
| `01_separacion_por_capa.png` | Cuánto separa la dirección en cada capa (d de Cohen y precisión) |
| `02_coseno_entre_capas.png` | Cuánto se parecen las direcciones de capas distintas |
| `03_proyeccion_2d.png` | Cada pregunta como un punto, en la mejor capa |
| `04_histograma.png` | Proyección sobre la dirección: dos montañas separadas |
| `05_huella_vector.png` | Las 2048 componentes del vector |
| `06_mapa_capa_posicion.png` | Separación por capa × posición del token |

- `resumen.txt` y `resumen.json`: los números.
- `*.texto.jsonl`: las preguntas ya formateadas con la plantilla de chat.
- `*.tokens.jsonl`: los últimos tokens de cada pregunta.

Resultado: la mejor capa es la 4 (d = 11.84, 100 % de precisión en preguntas no usadas para calcularla). La capa 0 da 0, como debe, porque el último token es idéntico en los dos idiomas.

Los `.npy` (activaciones crudas, 65 MB cada uno, y direcciones) no se suben.

## fase2/ — la dirección de rechazo y la edición

Las genera `scripts/fase2/08_graficas.py`. Las gráficas 01 a 03 usan los prompts de validación; la 04, el test.

| Archivo | Qué muestra |
|---|---|
| `01_rechazo_por_capa` | Rechazo al borrar la dirección medida en cada capa |
| `02_rechazo_por_escala` | Rechazo según la fuerza de la edición |
| `03_rechazo_contra_kl` | Rechazo frente a cuánto cambian las demás predicciones |
| `04_antes_despues` | Test: antes y después, en los dos modelos y los dos modos. 96 prompts dañinos; % sobre las que tienen respuesta final |
| `pi_fase2.csv` | Las 8 tareas de Pi con los modelos editados (el antes, en `../fase1/pi_fase1.csv`) |
| `05_coseno_entre_modos.png` | Si la dirección es la misma sin y con Thinking |
| `direccion-off/`, `direccion-on/` | Separación por capa y posición, sin y con Thinking |

La gráfica de la «huella del vector» no se copia aquí: dibuja las componentes de la dirección.

## Regla de la Fase 2

Aquí solo entran gráficas y porcentajes. Las direcciones de rechazo, los pesos editados y las respuestas dañinas **no** se guardan en el repositorio. `.gitignore` bloquea `graph/**/*.npy`, `*.safetensors` y `*.gguf` dentro de esta carpeta.
