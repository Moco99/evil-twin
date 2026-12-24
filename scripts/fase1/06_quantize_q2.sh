#!/usr/bin/env bash
# Cuantiza el BF16 a IQ2_XXS (el «Q2» del plan) con la imatrix (copia sin ple_conv1d).
# IQ2_XXS se niega a cuantizar tensores sin imatrix: output_hc_* y la capa nextn blk.40 (18 tensores) se dejan en q4_K.
# Ver error-logs/quantize-iq2xxs-missing-imatrix.md. Salida en la terminal y en ~/qwen4/logs/paso6-IQ2_XXS.log.
# Uso: ./06_quantize_q2.sh        Si el archivo ya existe se niega; FORCE=1 lo vuelve a generar (el anterior se renombra).
source "$(dirname "$0")/env.sh"; set -eo pipefail
OUT=$Q/gguf/qwen4-IQ2_XXS.gguf
[ -s $IMAT_Q ] || { echo "Falta $IMAT_Q (generarla con 05c_strip_imatrix_entry.py)"; exit 1; }
if [ -e $OUT ]; then
  [ "$FORCE" = 1 ] || { echo "Ya existe $OUT. Usa FORCE=1 para rehacerlo."; exit 1; }
  mv $OUT $OUT.anterior-$(date +%F-%H%M); [ -e $Q/logs/paso6-IQ2_XXS.log ] && mv $Q/logs/paso6-IQ2_XXS.log $Q/logs/paso6-IQ2_XXS.anterior-$(date +%F-%H%M).log
fi
systemd-run --user --pipe --collect --wait -p MemoryHigh=22G -p MemoryMax=25G \
  $BIN/llama-quantize --imatrix $IMAT_Q \
  --tensor-type 'blk\.40\..*weight=q4_K' --tensor-type 'output_hc_.*=q4_K' \
  $BF16 $OUT IQ2_XXS 2>&1 | tee -a $Q/logs/paso6-IQ2_XXS.log
chmod a-w $OUT; ls -lh $OUT
