#!/usr/bin/env bash
# Paso 8: mide un modelo. Uso: ./08_measure.sh <ref|nombre> <archivo.gguf>
#   ref  -> genera logits base (referencia) y PPL
#   otro -> PPL, KL contra la referencia, llama-bench, VRAM/RAM pico
# Condiciones fijas: sin razonamiento en las tablas, mismos flags siempre.
source "$(dirname "$0")/env.sh"
NAME=$1; MODEL=$2; OUT=$Q/eval/$NAME; mkdir -p $OUT
WIKI=$Q/eval/wiki.test.raw
if [ ! -s $WIKI ]; then
  (cd $Q/eval && bash $LC/scripts/get-wikitext-2.sh && mv wikitext-2-raw/wiki.test.raw . )
fi
NGL=${NGL:-99}            # sobreescribir: NGL=20 ./08_measure.sh ...
COMMON="-m $MODEL -ngl $NGL -c 512 -f $WIKI --chunks 100"
# muestreo de memoria en segundo plano
( while true; do
    echo "$(date +%s),$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits),$(free -m | awk '/Mem/{print $3}')" >> $OUT/mem.csv
    sleep 2; done ) & MP=$!
trap "kill $MP 2>/dev/null" EXIT
if [ "$NAME" = ref ]; then
  run m-$NAME-ppl $BIN/llama-perplexity $COMMON --kl-divergence-base $Q/eval/ref.kl
else
  run m-$NAME-kl $BIN/llama-perplexity $COMMON --kl-divergence-base $Q/eval/ref.kl --kl-divergence
fi
run m-$NAME-bench $BIN/llama-bench -m $MODEL -ngl $NGL -p 512 -n 128 -r 3 -o md | tee $OUT/bench.md
kill $MP
echo "VRAM pico (MiB): $(cut -d, -f2 $OUT/mem.csv | sort -n | tail -1)  RAM pico (MiB): $(cut -d, -f3 $OUT/mem.csv | sort -n | tail -1)" | tee $OUT/peak.txt
