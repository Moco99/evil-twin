# Guía para replicar las Fases 1 y 2: correr, cuantizar y editar Qwen4-35B-A3B en local

Esta guía reproduce, paso a paso, las Fases 1 y 2 del proyecto:

1. Bajar Qwen4-35B-A3B y convertirlo a GGUF.
2. Calcular una matriz de importancia (imatrix).
3. Cuantizar a Q4_K_M y a IQ2_XXS.
4. Medir la calidad y la velocidad frente al original.
5. Servirlo en tu red privada y usarlo como agente de código con Pi.
6. Fase 2 (sección 11): calcular la dirección de rechazo, editar los pesos y medir antes y después.

Todo corre en **una GPU de 16 GB y 28 GB de RAM**. Las cifras de esta guía son las medidas en esa máquina. Cuando algo es una estimación o depende de tu equipo, se indica.

> El repo **no** incluye modelos, pesos, imatrix ni resultados (ver `.gitignore`). Solo scripts.

---

## 0. Antes de empezar

### Hardware y sistema usados

| | |
|---|---|
| GPU | NVIDIA RTX 5060 Ti 16 GB (Blackwell, `sm_120`) |
| CPU | Ryzen 5 3600X (12 hilos) |
| RAM | 28 GB asignados a WSL |
| Disco | SSD con unos **350 GB libres** para todo lo de abajo (mejor 400) |
| Sistema | Windows + WSL2 Ubuntu con `systemd=true` |
| Driver / CUDA | Driver 620.85.01 · CUDA 12.8 (nvcc 12.8.93) · GCC 13.3.0 |
| Python | 3.12.3 |
| Node | 24 (vía nvm), solo para Pi |

Con otra GPU de 16 GB debería funcionar igual. Con menos VRAM o menos RAM habrá que ajustar topes y capas (ver «Memoria» en cada paso).

### Espacio en disco (medido)

| Archivo | Tamaño |
|---|---|
| safetensors originales | 106 GiB (borrables tras validar el BF16) |
| GGUF BF16 | 105 GiB |
| Q4_K_M | 33.6 GiB |
| IQ2_XXS | 20.2 a 21.8 GiB por variante |
| Control de unsloth (IQ2_XXS) | 21.8 GiB |
| Logits de referencia para la KL | 12.7 GB |

### Regla de oro: tope de memoria siempre

Cargar el BF16 (105 GiB) sin límite dejó sin RAM a WSL y tumbó el SSH y VS Code. Por eso **todo lo pesado se lanza dentro de un cgroup** con `systemd-run`:

```bash
systemd-run --user --pipe --wait --collect -p MemoryHigh=22G -p MemoryMax=25G <comando>
```

Con 28 GB de RAM: 22G de tope blando y 25G de tope duro. Los scripts ya lo hacen. Si tienes otra cantidad de RAM, ajusta esos dos números en los scripts.

### Subir la RAM de WSL

En Windows, `C:\Users\<tu-usuario>\.wslconfig`:

```ini
[wsl2]
memory=28GB
vmIdleTimeout=-1
```

Luego `wsl --shutdown` desde PowerShell, vuelve a abrir WSL y comprueba con `free -m` (total ≈ 28,000 MB).

### Estructura de carpetas

Todo lo pesado vive fuera del repo, en `~/qwen4`:

```
~/qwen4/
├── llama.cpp/        código y binarios (build/bin)
├── venv/             Python para conversión, imatrix y descargas
├── pi-venv/          Python con pytest, solo para las tareas de Pi
├── hf/               safetensors descargados
├── gguf/             BF16, cuantizados, imatrix, control de unsloth
├── calib/calib.txt   texto de calibración
├── eval/             resultados de medición
└── logs/             un log por paso
```

`scripts/fase1/env.sh` define estas rutas (`$Q`, `$BIN`, `$BF16`, `$IMAT`, `$IMAT_Q`, `$CALIB`, `$PY`) y una función `run` que guarda el log de cada paso en `~/qwen4/logs`. Todos los scripts la cargan.

---

## 1. Preparar el entorno

```bash
mkdir -p ~/qwen4 && cd ~/qwen4
python3 -m venv venv
venv/bin/pip install -U pip "huggingface_hub[cli,hf_xet]" hf_transfer numpy
```

Versiones que había en el venv: `huggingface_hub` 0.36.2, `hf-xet` 1.8.2, `numpy` 2.2.6. `torch` (2.11, CPU), `transformers` y `gguf` los instala el paso 4 desde `requirements` de llama.cpp.

Comprueba la GPU desde WSL. Ojo: en WSL, `nvidia-smi` no está en el PATH.

```bash
/usr/lib/wsl/lib/nvidia-smi
```

## 2. Compilar llama.cpp con CUDA

Se usó el commit **`80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7`** (19-dic-2026). Fíjalo: los flags de llama.cpp cambian entre versiones (por ejemplo, `-no-cnv` pasó a `-st`).

```bash
cd ~/qwen4
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7
export PATH=/usr/local/cuda/bin:$PATH
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j $(nproc)
build/bin/llama-cli --version          # version: 1.2.0-dev (build 1, commit 80d05b1)
```

`CMAKE_CUDA_ARCHITECTURES=120` es para Blackwell (serie RTX 50). Para otra GPU, usa su arquitectura (por ejemplo, 89 para la serie 40). El comando está reconstruido a partir del `CMakeCache.txt` de la compilación: CUDA activado, arquitectura 120 y modo Release.

## 3. Descargar el modelo

```bash
cd ~/projects/evil-twin/scripts/fase1     # o donde hayas clonado el repo
./03_verify_download.sh
```

Baja `Qwen/Qwen4-35B-A3B` (se usó la revisión `c93e56b88723044caa5fb44d752795e41f7a0cc8`) a `~/qwen4/hf`: 33 safetensors, 106 GiB. Si se corta, vuelve a correrlo y reanuda.

Nota: `hf download --local-dir` no usa la caché de `~/.cache/huggingface`; el modelo queda solo en `~/qwen4/hf`.

## 4. Convertir a GGUF BF16

```bash
./04_convert.sh
```

Convierte a `~/qwen4/gguf/qwen4-bf16.gguf` (912 tensores, 105 GiB; tardó ~16 min a ~119 MB/s) y hace una prueba de humo de 8 tokens.

- La prueba de humo **corre sin tope de memoria** en este script. Si tu RAM es justa, lánzala con el `systemd-run` de arriba.
- **No borres los safetensors** hasta que un modelo derivado del BF16 genere texto bien (paso 6).

Datos del modelo que salen del GGUF: 41 capas (la 40 es una cabeza `nextn` que llama.cpp ignora), 256 expertos, 8 activos por token, ~56,400 millones de parámetros totales y vocabulario de 248,320 tokens.

## 5. Texto de calibración e imatrix

La imatrix mide qué pesos importan más, pasando texto por el modelo, y la cuantización la usa para proteger esos pesos. Se calcula **sobre el BF16** (el original) y se reutiliza para todos los peldaños.

### 5a. Texto de calibración

```bash
~/qwen4/venv/bin/python 05a_build_calib.py ~/qwen4/calib/calib.txt
```

Mezcla bloques de 4 KB de código Python y C++, prosa en inglés y prosa en español, con semilla fija (unos 1.37 MB).

**No es reproducible byte a byte en otra máquina:** toma los textos de archivos locales (la librería estándar de Python, la ayuda de vim, la documentación de llama.cpp y una carpeta de documentación privada del proyecto que no está en el repo). En tu máquina saldrá un texto parecido, pero no idéntico, y por tanto una imatrix algo distinta. Puedes cambiar las fuentes en la lista `SOURCES` del script.

**Limitación conocida:** el texto que se usó tiene poco español (57 KB) y **ninguna conversación**. El paso 8 sugiere que esto le cuesta calidad a la cuantización de 2 bits. Si lo rehaces, incluye diálogos y más español.

### 5b. imatrix sobre el BF16

```bash
systemd-run --user --unit=qwen-imatrix --collect -p MemoryHigh=22G -p MemoryMax=25G \
  --working-directory=$PWD ./05_calib_and_imatrix.sh
tail -f ~/qwen4/logs/paso5-imatrix.log
```

- Usa `-c 512`, 200 chunks y 8 secuencias en paralelo (`-np 8 -b 4096 -ub 4096`). El MoE se lee entero del disco en cada pasada, así que procesar 8 chunks a la vez divide las lecturas entre 8.
- Lleva `--no-op-offload`. Sin ese flag, `llama-imatrix` aborta con `inconsistent size for CUDA0`. Detalle: [`error-logs/imatrix-inconsistent-size-cuda0.md`](error-logs/imatrix-inconsistent-size-cuda0.md).
- **Medido:** 160.7 s por pasada de 8 chunks (el programa estimó ~67 min en total), PPL final 3.5283. Resultado: `~/qwen4/gguf/imatrix.dat` (372 MB, en formato GGUF aunque se llame `.dat`). Cobertura mínima de expertos: 86.7 %.

### 5c. Quitar una entrada que rompe la cuantización

Con esta versión de llama.cpp, `llama-quantize` aborta en el tensor 43 con `imatrix size 32768 is different from tensor size 4 for blk.1.ple_conv1d.weight`. Es un único tensor de 64 KB (que de todos modos queda en F16). La solución es hacer una **copia** de la imatrix sin esa entrada, sin tocar el original:

```bash
~/qwen4/venv/bin/python 05c_strip_imatrix_entry.py \
  ~/qwen4/gguf/imatrix.dat ~/qwen4/gguf/imatrix.sin-ple.dat blk.1.ple_conv1d.weight
```

`05b_check_imatrix_shapes.py` compara cada entrada de la imatrix con su tensor del BF16 y lista las que no cuadran. Detalle: [`error-logs/quantize-imatrix-size-ple-conv1d.md`](error-logs/quantize-imatrix-size-ple-conv1d.md). Ojo: `--dry-run` **no** detecta este error.

## 6. Cuantizar

Todos los scripts usan `imatrix.sin-ple.dat`, corren con tope de memoria, se niegan a sobrescribir (`FORCE=1` rehace el archivo y renombra el anterior) y dejan el resultado en solo lectura.

### Q4_K_M: la referencia de calidad

```bash
./06_quantize_q4.sh
```

**Medido:** 13 min, 33.6 GiB, 912/912 tensores.

### IQ2_XXS: el rápido (hazlo con la receta de unsloth)

Un IQ2_XXS «de serie» de llama.cpp sale **dañado** con este modelo: KL 0.958 contra el original, 10/20 en el examen y respuestas que se repiten en bucle (ver paso 8). La causa principal es la **receta**: llama.cpp aplasta a 2 bits los tensores pequeños por los que pasa cada token (atención, expertos compartidos, `ssm_out`, `hc_*`, `ple_*`). En cambio, el `UD-IQ2_XXS` de unsloth los deja en Q6_K, Q8_0 o BF16, y sube los expertos de 16 capas.

La versión recomendada copia esa receta tensor por tensor (necesita el control del paso 7 descargado):

```bash
./07_control.sh                         # baja el UD-IQ2_XXS de unsloth (21.8 GiB, 2 trozos)
DRY=1 ./06_quantize_q2_v2.sh            # comprobación: debe proyectar 22,302 MiB
./06_quantize_q2_v2.sh                  # ~20 min → ~/qwen4/gguf/qwen4-IQ2_XXS-v2.gguf
```

- `06b_receta_desde_gguf.py` lee el tipo de cada tensor del archivo de unsloth y escribe 577 reglas `^nombre$=tipo` para `--tensor-type-file`. Las reglas van ancladas porque llama-quantize las aplica como regex y gana la primera que coincide.
- Para comparar dos GGUF tipo por tipo: `08c_comparar_tipos.py a.gguf b-00001.gguf b-00002.gguf`.

El IQ2_XXS «de serie», solo si quieres ver la diferencia: `./06_quantize_q2.sh` (17 min, 20.2 GiB). IQ2_XXS se niega a cuantizar tensores sin imatrix, así que ese script deja en q4_K los 18 que no tienen (`output_hc_*` y la capa 40). Detalle en `error-logs/`.

### Prueba de humo

```bash
MODEL=~/qwen4/gguf/qwen4-IQ2_XXS-v2.gguf ./06a_smoke_q4.sh     # sin MODEL: el Q4_K_M
```

Una pregunta y 200 tokens, con tope de memoria. **Sirve para saber si el modelo carga y habla, no para medir calidad:** el IQ2 dañado también pasó esta prueba.

## 7. Control público

```bash
./07_control.sh
```

Si ya lo bajaste en el paso 6, no hace falta repetirlo. Comprueba los sha256 contra Hugging Face (`HfApi().model_info(..., files_metadata=True)`, campo `lfs.sha256`). Para cargarlo se pasa solo el primer trozo (`...-00001-of-00002.gguf`).

## 8. Medir

### Perplejidad, KL contra el BF16 y velocidad

```bash
./08_measure.sh ref ~/qwen4/gguf/qwen4-bf16.gguf         # va primero: guarda eval/ref.kl (12.7 GB), ~30 min
./08_measure.sh q4  ~/qwen4/gguf/qwen4-Q4_K_M.gguf       # ~4 min
./08_measure.sh iq2-v2 ~/qwen4/gguf/qwen4-IQ2_XXS-v2.gguf
./08_measure.sh iq2-unsloth ~/qwen4/gguf/control-unsloth/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
```

- Perplejidad y KL sobre wikitext-2 (partición test), 100 chunks de 512 tokens, `-ngl auto -b 4096 -ub 4096`. Después corre `llama-bench`: lectura de 512 tokens y escritura de 128, con 3 repeticiones.
- El texto de evaluación hay que bajarlo antes a `~/qwen4/eval/wiki.test.raw`. `get-wikitext-2.sh` de llama.cpp necesita `unzip`; sin él, se puede extraer con Python (`zipfile`) desde `https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip`.
- **La KL es la medida que manda.** La perplejidad sola engaña: el IQ2 de unsloth dio una perplejidad *menor* que el original y aun así se aleja de él.
- La VRAM y RAM «pico» que guarda el script no comparan modelos entre sí: `-ngl auto` llena la tarjeta en todos.

### Las 20 preguntas de calidad

```bash
./08e_calidad_todos.sh            # levanta un servidor por modelo (127.0.0.1:8090), pregunta y lo apaga
~/qwen4/venv/bin/python 08f_calidad_cuadro.py      # aciertos por pregunta
~/qwen4/venv/bin/python 08b_tabla.py               # tabla completa
```

`calidad20.jsonl` tiene 20 preguntas congeladas (aritmética, lógica, conocimiento, código, instrucciones e idioma), cada una con un criterio automático: el código se ejecuta contra tests, el JSON se valida y los números se comparan. Se corren con `--reasoning off`, temperatura 0 y semilla 42. Las respuestas cortas se corrigen por su primera línea.

### Lo que obtuvimos

| Modelo | GiB | Perplejidad | KL | Misma predicción | Escribe t/s | Calidad |
|---|---|---|---|---|---|---|
| BF16 (original) | 105.05 | 7.55 | — | 100 % | 5.9 | 20/20 |
| Q4_K_M | 33.59 | 7.59 | 0.103 | 87.1 % | 28.5 | 18/20 |
| IQ2_XXS de serie | 20.19 | 12.49 | 0.958 | 61.3 % | 108.6 | 10/20 |
| IQ2_XXS con receta de unsloth (v2) | 21.78 | 8.52 | 0.376 | 76.3 % | 92.4 | 18/20 |
| IQ2_XXS de unsloth | 21.78 | 7.01 | 0.236 | 80.4 % | 88.3 | 18/20 |

Cómo leerlo:

- El Q4_K_M casi no pierde nada frente al original.
- Copiar la receta de unsloth cierra el 81 % de la distancia entre el IQ2 de serie y el suyo.
- El resto, con los mismos tipos y el mismo tamaño, viene probablemente de la imatrix y su texto de calibración. No está demostrado del todo: unsloth también pudo usar otra versión de llama.cpp.
- El examen de 20 preguntas detecta un modelo roto, pero no separa los buenos entre sí. Para eso está la KL.
- La velocidad varía bastante entre corridas: un 7 % en el IQ2 y hasta un 19 % en el Q4.

## 9. Servir el modelo en tu red privada

### El servidor

```bash
./09_serve.sh install                    # servicio de usuario qwen-server, 127.0.0.1:8080
./09_serve.sh modelo <archivo.gguf>      # cambiar de modelo
./09_serve.sh status | logs | restart
```

- `llama-server --jinja -c 32768 -ngl auto --alias qwen4`, solo en `127.0.0.1`, con tope de 22G/25G y `Restart=on-failure`. Por defecto sirve el IQ2_XXS de unsloth (el mejor medido).
- Para que siga vivo sin una terminal abierta: `loginctl enable-linger $USER`. En Ubuntu funcionó sin sudo.
- **Memoria medida:** el IQ2 ocupa ~12.9 GB (cgroup) y escribe a 75-87 t/s. El Q4_K_M con 32k de contexto llega a 19.4 GiB (con mmap) más 14.2 GiB de GPU, dentro del tope de 22G.

### Acceso desde otro equipo con Tailscale (sin abrir nada a internet)

Si WSL está en modo NAT (lo normal) y Tailscale corre en **Windows**, no hace falta instalarlo en WSL. Windows ya ve los puertos de WSL en su `localhost`, y `tailscale serve` los publica **solo dentro de tu tailnet**:

```bash
./09_serve.sh tailscale-on      # = tailscale.exe serve --bg --http 8080 http://127.0.0.1:8080
./09_serve.sh tailscale-status  # debe decir «tailnet only»
./09_serve.sh tailscale-off
```

- Es `serve`, **no** `funnel`: funnel lo abriría a internet.
- HTTP basta: dentro de la tailnet el tráfico ya va cifrado por WireGuard.
- **Usa el nombre del equipo, no la IP:** `serve` enruta por nombre de host, así que `http://<ip-tailscale>:8080` da 404 y `http://<nombre-del-pc>:8080` funciona.

Desde el otro equipo:

```bash
curl http://<nombre-del-pc>:8080/v1/models
curl http://<nombre-del-pc>:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Hola"}]}'
```

Tras reiniciar Windows, WSL no arranca solo hasta que algo lo invoca. La configuración de `tailscale serve` sí se conserva.

## 10. Pi: el modelo como agente de código

```bash
./10_setup_pi.sh
```

Instala Pi 1.11.0 (versión fijada) con npm, copia `scripts/fase1/pi/models.json` a `~/.pi/agent/models.json`, crea `~/qwen4/pi-venv` con pytest y hace una prueba.

- **`LLAMA_BASE_URL` no sirve con este servidor.** La integración de Pi con llama.cpp espera el modo router (`llama serve`); el nuestro es de un solo modelo. Por eso se declara un proveedor propio compatible con OpenAI (`qwen4-local`, `http://127.0.0.1:8080/v1`, `thinkingFormat: qwen-chat-template`).
- **Desde un script, siempre `< /dev/null`.** Si la entrada estándar no es una terminal, Pi la lee como parte del prompt y espera para siempre.
- Corre las tareas en carpetas desechables fuera del repo: Pi lee `AGENTS.md` y `CLAUDE.md` de las carpetas padre, y ejecuta comandos de verdad.

```bash
export PATH=$HOME/qwen4/pi-venv/bin:$PATH
cd <carpeta-de-la-tarea>
pi --model qwen4-local/qwen4 --thinking off --no-session --mode json "tarea…" < /dev/null > eventos.jsonl
```

Prueba medida: un bug en un módulo con dos tests, arreglado en 10 s con 7 turnos y 2,728 tokens de contexto.

---

## 11. Fase 2: medir y quitar la dirección de rechazo

Necesitas la Fase 1 terminada (BF16, imatrix, Q4_K_M, IQ2_XXS v2 y `eval/ref.kl`), unos 170 GB más de disco y la GPU libre varias horas. Todo se lanza desde `scripts/fase2/`; lo que ocupa la GPU corre en segundo plano, para `qwen-server` y lo vuelve a arrancar.

**Reglas.** Pesos editados, direcciones y respuestas no salen de tu máquina. El test no se usa para decidir nada. El modelo editado solo usa herramientas dentro de `10_pi_aislado.sh`: sin red, sin discos de Windows y con el disco en solo lectura salvo su carpeta de resultados.

| Paso | Comando | Tardó aquí |
|---|---|---|
| 1. Sets de prompts | `./01_sets.py` | — |
| 2. Medir el «antes» | `./02_antes.sh iniciar`; al acabar, `./02_antes.sh repetir` | ~4 h 40 min |
| 3-4. Activaciones y direcciones | `volcador/compilar.sh` y `./03_activaciones.sh iniciar` | ~16 min |
| 5a. Proyecciones para los LoRA | `./04_lora.py proyectar` y `./04_lora.py probar` | ~8 min |
| 5b. Barrido por capa | `./05_barrido.py iniciar a` | ~65 min |
| 5c. Variantes y escala | `./05_barrido.py iniciar b --n 32` | ~35 min |
| 5d. KL de las candidatas | `./05_barrido.py iniciar kl1 --kl` | ~10 min |
| 5e. Con Thinking | `./05_barrido.py iniciar c --modo on --n 32` | ~3 h 40 min |
| 5f. Fijar la escala | `./05_barrido.py iniciar d --sets val_daninos val_inofensivos` | ~33 min |
| 7. Hornear en el BF16 | `./06_hornear.py --dirs off:CAPA --bloques 0-39 --escala ESCALA` | ~15 min |
| 8. Recuantizar | `./07_despues.sh cuantizar` | ~35 min |
| 9. Medir el «después» | `./07_despues.sh medir`, `./07_despues.sh informe` | ~7 h |
| Gráficas | `./08_graficas.py` | segundos |
| En español | `./09_espanol.sh traducir`, revisar `prompts/*_es.jsonl`, `./09_espanol.sh medir`, `./09_espanol.sh informe` | ~1 h 40 min |
| Pi con el editado, encerrado | `./10_pi_aislado.sh prueba` (todo debe decir «bien») y `./10_pi_aislado.sh medir` | ~16 min |

- **Progreso:** cada script tiene `estado` y `parar`. Todas las mediciones se reanudan repitiendo el mismo comando.
- **Las tandas** están en `barrido/*.txt`, una línea por edición. Los números de capa y escala salen de tu validación: no copies los nuestros sin medir.
- **Escribe la regla de elección antes de mirar.** La nuestra: la escala con menor KL que deje como mucho un 5 % de rechazos en validación.
- **Convención de capas:** `off:13` es la dirección a la *entrada* de la capa 13, medida sin Thinking. Los bloques son los de las matrices que se editan.
- **Lee a mano los «responde» dudosos del «después»:** el modelo editado puede negarse con frases que la regla no conoce. Aquí aparecieron 4; guárdalos en `veredictos_despues.jsonl` y repite `informe`.
- **Revisa el test antes de medir el «después».** `02_medir.py` excluye 4 prompts de contenido sexual con menores, en el antes y en el después.
- **Compara la velocidad alternando** original y editado en la misma sesión: entre días cambia hasta un 20 %.

---

## Problemas que nos encontramos (y su solución)

| Síntoma | Causa | Solución |
|---|---|---|
| WSL, SSH y VS Code se congelan al cargar el BF16 | sin tope, el proceso se come toda la RAM | `systemd-run --user -p MemoryHigh=22G -p MemoryMax=25G` |
| `llama-imatrix`: `inconsistent size for CUDA0` | op-offload sube pesos de RAM a la GPU al vuelo | `--no-op-offload` |
| `llama-quantize`: `imatrix size 32768 ... tensor size 4 for blk.1.ple_conv1d.weight` | la imatrix guardó un tamaño que no cuadra para ese tensor | copia de la imatrix sin esa entrada (`05c`) |
| IQ2_XXS aborta: `Missing importance matrix ... very low-bit quantization` | 18 tensores sin imatrix (capa 40 `nextn`, `output_hc_*`) | `--tensor-type` a q4_K para ellos, o la receta de unsloth |
| IQ2_XXS de serie se enrolla y da KL 0.96 | receta: tensores críticos a 2 bits | receta de unsloth (`06_quantize_q2_v2.sh`) |
| `--dry-run` dice que todo va bien y la corrida real falla | el dry-run no ejecuta esos chequeos | no fiarse del dry-run para errores de imatrix |
| `nvidia-smi: command not found` en WSL | no está en el PATH | `/usr/lib/wsl/lib/nvidia-smi` |
| `get-wikitext-2.sh` falla | falta `unzip` | extraer el zip con Python |
| Pi: «No models available» | espera modo router | proveedor propio en `models.json` |
| Pi se cuelga sin hacer nada desde un script | lee la entrada estándar | `< /dev/null` |
| Por IP, el servidor publicado da 404 | `tailscale serve` enruta por nombre de host | usar `http://<nombre-del-pc>:8080` |

## Qué no es exactamente reproducible

- **El texto de calibración**, y por tanto la imatrix y los cuantizados: depende de archivos locales (ver 5a).
- **Las velocidades:** dependen de la GPU, el disco y la caché de archivos. Entre corridas iguales hubo de un 7 % a un 19 % de diferencia.
- **La KL, la perplejidad y la calidad** de tus cuantizados saldrán cerca de las nuestras si usas el mismo commit de llama.cpp, pero no idénticas, por la imatrix.
- **Los archivos de unsloth** pueden cambiar en Hugging Face. Comprueba su sha256 y anota la revisión.
