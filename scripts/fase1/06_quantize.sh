#!/usr/bin/env bash
# Paso 6: cuantiza con la imatrix. Uso: ./06_quantize.sh [Q4_K_M IQ2_XXS Q3_K_M ...]
source "$(dirname "$0")/env.sh"; set -e
TYPES=${@:-Q4_K_M IQ2_XXS}
[ -s $IMAT_Q ] || { echo "Falta imatrix: $IMAT_Q (generarla con 05c_strip_imatrix_entry.py)"; exit 1; }
for T in $TYPES; do
  # Formatos de muy pocos bits (IQ2_*) se niegan a cuantizar un tensor sin imatrix. Estos 18 tensores
  # (output_hc_* y la capa nextn blk.40, ignorada por llama.cpp) no tienen: se dejan en q4_K.
  # Ver error-logs/quantize-iq2xxs-missing-imatrix.md. Q4_K_M no lo necesita.
  TT=()
  case $T in IQ2_*|IQ1_*) TT=(--tensor-type 'blk\.40\..*weight=q4_K' --tensor-type 'output_hc_.*=q4_K');; esac
  run paso6-$T $BIN/llama-quantize --imatrix $IMAT_Q "${TT[@]}" $BF16 $Q/gguf/qwen4-$T.gguf $T
done
ls -lh $Q/gguf/*.gguf
chmod a-w $BF16 $Q/gguf/qwen4-*.gguf   # originales de solo lectura (compuerta Fase 2)
