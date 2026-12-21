#!/usr/bin/env bash
# Paso 6: cuantiza con la imatrix. Uso: ./06_quantize.sh [Q4_K_M IQ2_XXS Q3_K_M ...]
source "$(dirname "$0")/env.sh"; set -e
TYPES=${@:-Q4_K_M IQ2_XXS}
[ -s $IMAT_Q ] || { echo "Falta imatrix: $IMAT_Q (generarla con 05c_strip_imatrix_entry.py)"; exit 1; }
for T in $TYPES; do
  run paso6-$T $BIN/llama-quantize --imatrix $IMAT_Q $BF16 $Q/gguf/qwen4-$T.gguf $T
done
ls -lh $Q/gguf/*.gguf
chmod a-w $BF16 $Q/gguf/qwen4-*.gguf   # originales de solo lectura (compuerta Fase 2)
