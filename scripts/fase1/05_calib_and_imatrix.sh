#!/usr/bin/env bash
# Paso 5: texto de calibración + imatrix. Camino A (BF16 directo) o B (sobre Q8_0).
# Uso: ./05_calib_and_imatrix.sh [A|B]     (por defecto A: imatrix sobre el BF16, la fuente original)
# Ajustables por entorno: NP (secuencias en paralelo, def 8), CHUNKS (def 200), NGL (def auto)
source "$(dirname "$0")/env.sh"; set -e
PATHWAY=${1:-A}
NP=${NP:-8}; CHUNKS=${CHUNKS:-200}; NGL=${NGL:-auto}
# EXTRA: flags extra para llama-imatrix. --no-op-offload evita el error "inconsistent size for CUDA0"
# (los pesos de RAM subidos a la GPU al vuelo llegan al colector con el nombre "CUDA0").
EXTRA=${EXTRA---no-op-offload}
if [ ! -s $CALIB ]; then
  echo "Falta $CALIB. Arma un texto MIXTO (prosa general, código, conversación), ~1-2 MB."
  echo "Se reutiliza tal cual en Fase 2. Ejemplo mínimo: cat ~/qwen4/calib/src/* > $CALIB"; exit 1
fi
if [ "$PATHWAY" = B ]; then
  [ -s $Q8 ] || run paso5-q8 $BIN/llama-quantize $BF16 $Q8 Q8_0
  MODEL=$Q8
else MODEL=$BF16; fi
# -ngl bajo: el modelo no cabe en VRAM; ajustar si hay error de memoria
# NP chunks por pasada: el modelo (MoE, 256 expertos) se lee entero del disco en cada pasada,
# así que procesar NP chunks juntos divide las lecturas entre NP. -b/-ub deben alojar NP*512 tokens.
run paso5-imatrix $BIN/llama-imatrix -m $MODEL -f $CALIB -o $IMAT -ngl $NGL -c 512 -np $NP -b $((NP*512)) -ub $((NP*512)) --chunks $CHUNKS $EXTRA
cp $IMAT $Q/gguf/imatrix.$(date +%F).bak; cp $CALIB $Q/calib/calib.$(date +%F).bak
ls -lh $IMAT
