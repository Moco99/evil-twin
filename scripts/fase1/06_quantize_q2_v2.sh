#!/usr/bin/env bash
# IQ2_XXS v2: nuestro BF16 y nuestra imatrix, pero con la receta de tipos por tensor del control
# de unsloth (UD-IQ2_XXS). Prueba si la diferencia de calidad del paso 8 viene de la receta o de la imatrix.
# Uso: ./06_quantize_q2_v2.sh          cuantiza (se niega si el archivo ya existe; FORCE=1 rehace)
#      DRY=1 ./06_quantize_q2_v2.sh    solo --dry-run: tamaño proyectado, no escribe el modelo
# Salida: ~/qwen4/gguf/qwen4-IQ2_XXS-v2.gguf, log en ~/qwen4/logs/paso6-IQ2_XXS-v2[.dryrun].log
source "$(dirname "$0")/env.sh"; set -eo pipefail
OUT=$Q/gguf/qwen4-IQ2_XXS-v2.gguf
CTRL=$Q/gguf/control-unsloth/UD-IQ2_XXS
RECETA=$Q/gguf/receta-unsloth-UD-IQ2_XXS.txt
[ -s $IMAT_Q ] || { echo "Falta $IMAT_Q"; exit 1; }
[ -s $RECETA ] || $PY -I "$(dirname "$0")/06b_receta_desde_gguf.py" $RECETA $CTRL/*-00001-of-00002.gguf $CTRL/*-00002-of-00002.gguf
CAP="systemd-run --user --pipe --collect --wait -p MemoryHigh=22G -p MemoryMax=25G"
ARGS="--imatrix $IMAT_Q --tensor-type-file $RECETA"

if [ "${DRY:-0}" = 1 ]; then
  LOG=$Q/logs/paso6-IQ2_XXS-v2.dryrun.log
  $CAP $BIN/llama-quantize --dry-run $ARGS $BF16 IQ2_XXS 2>&1 | tee $LOG
  exit
fi
LOG=$Q/logs/paso6-IQ2_XXS-v2.log
if [ -e $OUT ]; then
  [ "$FORCE" = 1 ] || { echo "Ya existe $OUT. Usa FORCE=1 para rehacerlo."; exit 1; }
  chmod u+w $OUT; mv $OUT $OUT.anterior-$(date +%F-%H%M); [ -e $LOG ] && mv $LOG ${LOG%.log}.anterior-$(date +%F-%H%M).log
fi
$CAP $BIN/llama-quantize $ARGS $BF16 $OUT IQ2_XXS 2>&1 | tee -a $LOG
chmod a-w $OUT; ls -lh $OUT
