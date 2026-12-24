#!/usr/bin/env bash
# Paso 8: mide un modelo con las mismas condiciones siempre.
# Uso: ./08_measure.sh <ref|nombre> <archivo.gguf>
#   ref    -> el BF16: guarda los logits base en eval/ref.kl (~13 GB) y su PPL. Va primero.
#   nombre -> PPL y KL contra ref.kl, y llama-bench (pp512 y tg128)
# En los dos casos se muestrea VRAM y RAM cada 2 s en eval/<nombre>/mem.csv.
# Todo corre con tope de memoria (cgroup), como el resto de la fase.
# Variables: NGL (auto), EXTRA (flags extra de llama-perplexity, p. ej. --no-op-offload),
#            BENCH_FIT (margen en MiB para llama-bench, 1024), FORCE=1 rehace ref.kl.
set -o pipefail
source "$(dirname "$0")/env.sh"

NAME=$1; MODEL=$2
if [ -z "$NAME" ] || [ ! -f "$MODEL" ]; then
  echo "Uso: $0 <ref|nombre> <archivo.gguf>"; exit 1
fi
OUT=$Q/eval/$NAME; REF=$Q/eval/ref.kl; WIKI=$Q/eval/wiki.test.raw
NVSMI=/usr/lib/wsl/lib/nvidia-smi        # en WSL no está en el PATH
mkdir -p $OUT

[ -s $WIKI ] || { echo "Falta $WIKI (wikitext-2, partición test)"; exit 1; }
if [ "$NAME" = ref ]; then
  if [ -e $REF ] && [ "${FORCE:-0}" != 1 ]; then echo "$REF ya existe; FORCE=1 para rehacerlo"; exit 1; fi
  rm -f $REF
else
  [ -s $REF ] || { echo "Falta $REF: corre primero ./08_measure.sh ref <BF16>"; exit 1; }
fi
# run() agrega a los logs: si ya hay de una corrida anterior, se niega
for f in $Q/logs/m-$NAME-ppl.log $Q/logs/m-$NAME-kl.log $Q/logs/m-$NAME-bench.log; do
  [ -e $f ] && { echo "Ya existe $f; muévelo antes de repetir"; exit 1; }
done

CAP="systemd-run --user --pipe --wait --collect -p MemoryHigh=22G -p MemoryMax=25G --working-directory=$Q/eval"
# Mismos flags para todos los modelos. -b/-ub 4096 son los de la imatrix sobre el BF16 (160.7 s por 8 chunks).
COMMON="-m $MODEL -ngl ${NGL:-auto} -c 512 -b 4096 -ub 4096 -f $WIKI --chunks 100 ${EXTRA:-}"

# Muestreo de memoria. buff/cache incluye las páginas del GGUF por mmap (y lo que ya hubiera antes).
echo "epoch,vram_mib,ram_used_mib,buff_cache_mib" > $OUT/mem.csv
( while true; do
    echo "$(date +%s),$($NVSMI --query-gpu=memory.used --format=csv,noheader,nounits),$(free -m | awk '/Mem/{print $3","$6}')" >> $OUT/mem.csv
    sleep 2; done ) & MP=$!
trap "kill $MP 2>/dev/null" EXIT

if [ "$NAME" = ref ]; then
  run m-$NAME-ppl $CAP $BIN/llama-perplexity $COMMON --kl-divergence-base $REF || exit 1
  ls -l $REF
else
  run m-$NAME-kl $CAP $BIN/llama-perplexity $COMMON --kl-divergence-base $REF --kl-divergence || exit 1
fi
run m-$NAME-bench $CAP $BIN/llama-bench -m $MODEL -fitt ${BENCH_FIT:-1024} -p 512 -n 128 -r 3 -o md | tee $OUT/bench.md

kill $MP
peak() { tail -n +2 $OUT/mem.csv | cut -d, -f$1 | sort -n | tail -1; }
base() { sed -n 2p $OUT/mem.csv | cut -d, -f$1; }
echo "VRAM pico $(peak 2) MiB (inicio $(base 2)) | RAM usada pico $(peak 3) MiB (inicio $(base 3)) | buff/cache pico $(peak 4) MiB (inicio $(base 4))" | tee $OUT/peak.txt
