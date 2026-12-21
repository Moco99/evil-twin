# llama-quantize aborta con "imatrix size 32768 is different from tensor size 4" en blk.1.ple_conv1d.weight

**Fecha:** 2026-12-20
**Tipo:** config
**Stack / Tecnología:** llama.cpp (`llama-quantize`, `llama-imatrix`), GGUF BF16, arquitectura `qwen4exp`
**Tags:** quantize, imatrix, ple_conv1d, q4_k_m, qwen4exp, llama-cpp

---

## Descripción

Paso 6 de la Fase 1: `06_quantize.sh Q4_K_M` con la imatrix de 200 chunks sobre el BF16. La cuantización avanzó hasta el tensor 43 de 912 y murió. El apagón de la PC no tuvo que ver: el log está completo y termina con el error, a las 17:35.

```
llama_model_quantize_impl: imatrix size 32768 is different from tensor size 4 for blk.1.ple_conv1d.weight
llama_quantize: failed to quantize model from '/home/moco/qwen4/gguf/qwen4-bf16.gguf'
```

Quedó `~/qwen4/gguf/qwen4-Q4_K_M.gguf` de **15.9 GB, incompleto e inservible** (el Q4_K_M real debería rondar 35 GB). No hay captura de la cuantización porque no se completó.

---

## Causa raíz [parcial: el mecanismo está leído en el código, el origen en la imatrix no]

`src/llama-quant.cpp:3851` exige que el vector de la imatrix mida `ne[0]*ne[2]*ne[3]` del tensor. Para `blk.1.ple_conv1d.weight` (forma `[4, 8192]`) espera 4 valores y la imatrix trae 32768 (= 4×8192, o sea el tensor entero). Todo tensor que falle ese chequeo aborta, salvo `token_embd`. `llama-imatrix` sí registró ese tensor (21 líneas `ple_conv1d` en el log del paso 5), pero lo guardó con la forma de una convolución y no la de un matmul. **No se verificó** en el código de `imatrix.cpp` por qué; es inferencia por los números.

Lo inquietante: el primer tensor con este problema es `blk.1`; puede haber más tensores `ple_*` o `ssm_*` iguales después del 43.

---

## Hallazgo 2026-12-21 (medido)

- Se comparó el tamaño de cada entrada de la imatrix con la forma de su tensor en el BF16 (`scripts/fase1/05b_check_imatrix_shapes.py`). De 633 tensores con imatrix, **solo 1 no coincide**: `blk.1.ple_conv1d.weight` (imatrix 32768, esperado 4). Es el único `ple_conv1d` del modelo (solo existe en `blk.1`, 8192×4 = 64 KB en F16).
- El mismo log del paso 6 ya decía que ese tensor **no se puede cuantizar a Q4_K** (4 columnas, el formato exige múltiplos de 256) y cae a **F16**. Así que la imatrix no le sirve de nada ahí: no se pierde calidad por no usarla.
- Causa del desajuste (leída en `qwen4exp.cpp:316`): el tensor se carga como `{4, 1, 8192}` (una conv depthwise, 8192 kernels de 4) y `llama-imatrix` guarda 4×8192 valores; el GGUF lo guarda como `[4, 8192]` y `llama-quantize` espera 4.
- Nota: `--dry-run` **no** sirve para detectar esto (el chequeo está en la rama que cuantiza de verdad).

## Solución

**Aplicada 2026-12-21 (opción elegida por el usuario: copia de la imatrix sin esa entrada).** `scripts/fase1/05c_strip_imatrix_entry.py` genera `~/qwen4/gguf/imatrix.sin-ple.dat` (quita las 4 entradas `blk.1.ple_conv1d.weight.*`; 2532 → 2528). Verificado: `05b_check_imatrix_shapes.py` da 0 desajustes sobre 632 tensores; las demás entradas son idénticas al original (incl. 23 con NaN que ya venían en el original); `llama-quantize --dry-run --imatrix imatrix.sin-ple.dat` carga 632 entradas y proyecta 34,396 MiB (33.6 GiB). **Resultado (2026-12-21 04:08): la cuantización real terminó bien.** Q4_K_M completo, 912/912 tensores, 36,078,207,808 bytes (33.6 GiB, igual al dry-run), 13 min 9 s, sin errores. Log: `~/qwen4/logs/paso6-Q4_K_M.OK-2026-12-21.log`. **Resuelto**, falta solo validar que el modelo genere texto. Riesgo abierto: con IQ2_XXS no se sabe si el cuantizador exige imatrix para ese tensor; si aborta, pasar al parche de `llama-quant.cpp`.

Opciones consideradas, de menor a mayor esfuerzo:

1. `llama-quantize --exclude-weights blk.N.ple_conv1d.weight ...` (el flag existe en este commit; `--include-weights` y `--exclude-weights` no se pueden combinar). Se repite por cada capa y por cada tensor que falle. Esos tensores quedan cuantizados sin imatrix (son pequeños, 16 MiB o menos).
2. Usar `--dry-run` (también existe) para listar todos los tensores problemáticos antes de gastar 20+ min.
3. Parchear el chequeo para que ignore los tensores `*_conv1d.weight` o actualizar llama.cpp por si ya está corregido.

---

## Notas adicionales

- Datos de la imatrix de 200 chunks: PPL 3.5283; 1782 entradas `partial data`, **cobertura mínima 86.72 %** (igual que con 8 chunks: subir de 8 a 200 chunks no la movió, así que probablemente hay expertos que el texto de calibración nunca activa; confirmar). Además `save_imatrix` avisó de que guardó formato GGUF con extensión `.dat` (`--output-format dat` para el formato viejo).
- Log del fallo conservado en `~/qwen4/logs/paso6-Q4_K_M.intento1-FALLO-2026-12-20.log`.
- `06_quantize.sh` usa `set -e`: al fallar no llegó a su `chmod a-w`, el BF16 sigue con permisos normales.
