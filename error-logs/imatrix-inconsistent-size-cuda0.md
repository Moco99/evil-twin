# llama-imatrix aborta con "inconsistent size for CUDA0" sobre el BF16

**Fecha:** 2026-12-20
**Tipo:** config
**Stack / Tecnología:** llama.cpp (`llama-imatrix`), CUDA, GGUF BF16 parcialmente en RAM
**Tags:** imatrix, op-offload, cuda0, bf16, moe, llama-cpp

---

## Descripción

Paso 5 de la Fase 1: calcular la imatrix sobre el GGUF BF16 (106 GiB) con `-ngl auto -np 8 -b 4096 -ub 4096`. El modelo no cabe en VRAM, así que parte de los pesos vive en RAM. La prueba con 16 chunks murió a los ~26 s de empezar a calcular y no escribió ninguna imatrix.

---

## Causa raíz [inferida de la lectura del código, no probada con un parche]

Con `--op-offload` (activo por defecto), el scheduler sube al vuelo a la GPU los pesos que están en RAM y los copia en tensores llamados `s<N>#CUDA0#<nombre_real>` (`ggml/src/ggml-backend.cpp:1881`). `filter_tensor_name` (`tools/imatrix/imatrix.cpp:118`) devuelve el texto entre el primer y el segundo `#`, o sea `CUDA0`. Todos los pesos subidos acaban bajo la misma clave `CUDA0` en la imatrix, con tamaños distintos, y el chequeo de `imatrix.cpp:733` aborta con `exit(1)`.

```
E collect_imatrix: inconsistent size for CUDA0 (524288 vs 131072)
```

Commit de llama.cpp: `80d05b1e`.

---

## Solución

Desactivar el offload de operaciones: los pesos que están en RAM se calculan en la CPU y no pasan por el scheduler con ese nombre. `05_calib_and_imatrix.sh` ahora lo añade por defecto (variable `EXTRA`, `EXTRA=` vacía lo quita).

```bash
llama-imatrix ... --chunks 16 --no-op-offload
```

Estado: **resuelto y verificado (2026-12-20)**. Con el flag la corrida de 200 chunks terminó sin errores (PPL final 3.5283 ± 0.03867) y escribió `imatrix.dat` (372 MB) a las 15:50. Ojo: ese archivo luego provocó otro error distinto en `llama-quantize`; ver `quantize-imatrix-size-ple-conv1d.md`.

---

## Notas adicionales

- Alternativas descartadas por ahora: parchear `filter_tensor_name` para ignorar el prefijo `sN#DEV#` (más rápido, pero deja de ser el commit limpio y obliga a recompilar), y actualizar llama.cpp por si ya está corregido.
- Si la CPU resulta demasiado lenta con BF16 (Ryzen 5 3600X), la siguiente opción es el parche.
- Aviso menor aparte: `tail -f` falla si se lanza antes de que exista el log; poner `sleep 2` después de `systemd-run`.
