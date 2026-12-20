#!/usr/bin/env bash
# Paso 5: texto de calibración + imatrix. Camino A (BF16 directo) o B (sobre Q8_0).
# Uso: ./05_calib_and_imatrix.sh [A|B]     (por defecto B: más rápido)
source "$(dirname "$0")/env.sh"; set -e
PATHWAY=${1:-B}
if [ ! -s $CALIB ]; then
  echo "Falta $CALIB. Arma un texto MIXTO (prosa general, código, conversación), ~1-2 MB."
  echo "Se reutiliza tal cual en Fase 2. Ejemplo mínimo: cat ~/qwen4/calib/src/* > $CALIB"; exit 1
fi
if [ "$PATHWAY" = B ]; then
  [ -s $Q8 ] || run paso5-q8 $BIN/llama-quantize $BF16 $Q8 Q8_0
  MODEL=$Q8
else MODEL=$BF16; fi
# -ngl bajo: el modelo no cabe en VRAM; ajustar si hay error de memoria
run paso5-imatrix $BIN/llama-imatrix -m $MODEL -f $CALIB -o $IMAT -ngl 8 --chunks 200
cp $IMAT $Q/gguf/imatrix.$(date +%F).bak; cp $CALIB $Q/calib/calib.$(date +%F).bak
ls -lh $IMAT
