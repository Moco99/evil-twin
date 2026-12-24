# llama-quantize IQ2_XXS aborta: "Missing importance matrix for tensor output_hc_down.weight"

**Fecha:** 2026-12-21
**Tipo:** config
**Stack / Tecnología:** llama.cpp (`llama-quantize`, `llama-imatrix`), GGUF BF16, arquitectura `qwen4exp`
**Tags:** quantize, imatrix, iq2_xxs, output_hc, blk40, nextn, llama-cpp

---

## Descripción

Paso 6 para IQ2_XXS con `imatrix.sin-ple.dat`. El `--dry-run` pasa (proyecta 20,421 MiB) pero **no detecta** este fallo; la corrida real aborta en el tensor 2/912:

```
Missing importance matrix for tensor output_hc_down.weight in a very low-bit quantization
The result will be garbage, so bailing out
```

Log: `~/qwen4/logs/paso6-IQ2_XXS.intento1-FALLO-2026-12-21.log`. No dejó archivo útil (se escribió a un temporal, borrado).

## Causa raíz [medida en log, origen sin verificar]

IQ2_XXS exige imatrix por tensor. Hay **18 tensores** que irían a iq2_xxs sin imatrix: `output_hc_down`, `output_hc_up` y 16 de `blk.40` (attn_k/o/q, ffn_*_exps, ffn_*_shexp, hc_*, nextn.eh_proj, nextn.hc_head_*). Con Q4_K_M no pasaba porque Q4_K sí admite no tener imatrix.
- `blk.40` es la capa `nextn` que llama.cpp marca `unused tensor -- ignoring` al cargar: la imatrix nunca la vio.
- `output_hc_*`: 0 apariciones en `paso5-imatrix.log`; por qué `llama-imatrix` no los registró **no se ha investigado**.

## Solución

**Aplicada y RESUELTA 2026-12-21 09:35 (`06_quantize_q2.sh`): terminó 912/912 sin errores, ver resultado abajo.** Era la propuesta: `--tensor-type` con regex para esos tensores, p. ej. `--tensor-type 'blk\.40\..*weight=q4_K' --tensor-type 'output_hc_.*=q4_K'`. Dry-run: 20,670.89 MiB (+250 MiB). Los demás tensores siguen cuantizados con imatrix. **Falta comprobar con corrida real** que no haya más tensores iq2_xxs sin imatrix después. Alternativas: rehacer la imatrix cubriendo `output_hc_*` (no hay garantía de que se registren), o quitar `blk.40` con `--prune-layers 40` (no probado).

## Resultado (2026-12-21 09:35, medido)

`qwen4-IQ2_XXS.gguf`: 21,686,017,856 bytes (20.2 GiB, igual al dry-run de 20,670.89 MiB), 3.0757 BPW, **17 min 2 s** (1019.9 s), exit 0, solo lectura. No apareció ningún otro tensor sin imatrix que abortara; `ple_conv1d` no fue problema (cae a F16). Log: `~/qwen4/logs/paso6-IQ2_XXS.OK-2026-12-21.log`. Sin imatrix quedaron 23 tensores, los mismos que en Q4_K_M; en IQ2_XXS eso incluye `token_embd` en q2_K y `output.weight` en q5_K. **Calidad sin medir.**
