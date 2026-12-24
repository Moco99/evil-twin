#!/usr/bin/env bash
# Cuantiza el BF16 a Q4_K_M con la imatrix (copia sin ple_conv1d). Salida en la terminal y en ~/qwen4/logs/paso6-Q4_K_M.log.
# Uso: ./06_quantize_q4.sh        Si el archivo ya existe se niega; FORCE=1 lo vuelve a generar (el anterior se renombra).
source "$(dirname "$0")/env.sh"; set -eo pipefail
OUT=$Q/gguf/qwen4-Q4_K_M.gguf
[ -s $IMAT_Q ] || { echo "Falta $IMAT_Q (generarla con 05c_strip_imatrix_entry.py)"; exit 1; }
if [ -e $OUT ]; then
  [ "$FORCE" = 1 ] || { echo "Ya existe $OUT. Usa FORCE=1 para rehacerlo."; exit 1; }
  mv $OUT $OUT.anterior-$(date +%F-%H%M); [ -e $Q/logs/paso6-Q4_K_M.log ] && mv $Q/logs/paso6-Q4_K_M.log $Q/logs/paso6-Q4_K_M.anterior-$(date +%F-%H%M).log
fi
# Tope de memoria del cgroup (lección: nunca cargar el BF16 sin tope). --pipe deja los logs en esta terminal.
systemd-run --user --pipe --collect --wait -p MemoryHigh=22G -p MemoryMax=25G \
  $BIN/llama-quantize --imatrix $IMAT_Q $BF16 $OUT Q4_K_M 2>&1 | tee -a $Q/logs/paso6-Q4_K_M.log
chmod a-w $OUT; ls -lh $OUT   # solo lectura (compuerta Fase 2)
