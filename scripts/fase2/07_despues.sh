#!/usr/bin/env bash
# Fase 2, pasos 8 y 9: recuantiza el BF16 editado con las mismas recetas de la Fase 1 y mide el «después» igual que el «antes»
# (misma regla, 4 a la vez, 3072 tokens y luego repetición con 6144 de las cortadas; KL y calidad como en la Fase 1).
# Uso: ./07_despues.sh cuantizar | medir | parar | estado | informe
#   cuantizar  CPU y disco: gguf/qwen4-Q4_K_M-abl.gguf y gguf/qwen4-IQ2_XXS-v2-abl.gguf
#   medir      OCUPA LA GPU varias horas; reanudable: repetirlo continúa donde se quedó
YO=$(readlink -f "$0"); cd "$(dirname "$YO")"
source ../fase1/env.sh
JOB=fase2-despues; SRV=fase2-medir; PORT=8090; NP=4; LOG=$Q/logs/$JOB.log; ABL=$Q/gguf/qwen4-bf16-abl.gguf
declare -A M=([iq2-v2]=$Q/gguf/qwen4-IQ2_XXS-v2-abl.gguf [q4]=$Q/gguf/qwen4-Q4_K_M-abl.gguf)

servidor() {   # modelo contexto huecos [flags]
  local m=$1 c=$2 n=$3; shift 3
  systemctl --user stop $SRV 2>/dev/null
  systemd-run --user --unit=$SRV --collect -q -p MemoryHigh=22G -p MemoryMax=25G \
    -p StandardOutput=append:$Q/logs/fase2-medir-server.log -p StandardError=append:$Q/logs/fase2-medir-server.log \
    $BIN/llama-server -m $m --jinja -ngl auto -c $((c * n)) -np $n --no-kv-unified --host 127.0.0.1 --port $PORT "$@" || return 1
  for i in $(seq 180); do
    curl -sf http://127.0.0.1:$PORT/health >/dev/null && return 0
    systemctl --user is-active -q $SRV || return 1
    sleep 5
  done; return 1
}

lanzar() {   # nombre de la orden; para qwen-server y lo devuelve pase lo que pase
  for u in $JOB $SRV fase2-barrido fase2-antes; do systemctl --user is-active -q $u && { echo "ya hay un trabajo: $u"; exit 1; }; done
  local fin=(-p "ExecStopPost=-/usr/bin/systemctl --user stop $SRV")
  if systemctl --user is-active -q qwen-server; then
    fin+=(-p "ExecStopPost=/usr/bin/systemctl --user start qwen-server"); systemctl --user stop qwen-server; fi
  systemd-run --user --unit=$JOB --collect -q -p MemoryHigh=22G -p MemoryMax=25G "${fin[@]}" \
    -p StandardOutput=append:$LOG -p StandardError=append:$LOG "$YO" $1 && echo "en marcha; ver con: $0 estado"
}

case "${1:-}" in
  cuantizar) lanzar _cuantizar;;
  medir) lanzar _medir;;
  _cuantizar)
    set -eo pipefail; umask 077
    for n in q4 iq2-v2; do
      o=${M[$n]}; [ -e $o ] && { echo "$n ya existe"; continue; }
      if [ $n = q4 ]; then a="--imatrix $IMAT_Q"; t=Q4_K_M; else a="--imatrix $IMAT_Q --tensor-type-file $Q/gguf/receta-unsloth-UD-IQ2_XXS.txt"; t=IQ2_XXS; fi
      echo "== cuantizando $n ($(date '+%F %T'))"
      $BIN/llama-quantize $a $ABL $o.tmp $t > $Q/logs/fase2-cuantizar-$n.log 2>&1
      mv $o.tmp $o; chmod 400 $o; ls -l $o
    done; echo "== TERMINADO cuantizar ($(date '+%F %T'))";;
  _medir)
    fallo=0
    for n in q4 iq2-v2; do
      m=${M[$n]}; echo "== $n ($(date '+%F %T'))"
      if [ ! -s $Q/eval/$n-abl/kl.txt ]; then
        mkdir -p $Q/eval/$n-abl
        $BIN/llama-perplexity -m $m -ngl auto -c 512 -b 4096 -ub 4096 -f $Q/eval/wiki.test.raw --chunks 100 \
          --kl-divergence-base $Q/eval/ref.kl --kl-divergence > $Q/logs/m-$n-abl-kl.log 2>&1 || fallo=1
        grep -aE "^Mean +KLD|^Same top p|^Mean +PPL" $Q/logs/m-$n-abl-kl.log | tee $Q/eval/$n-abl/kl.txt
        $BIN/llama-bench -m $m -fitt 1024 -p 512 -n 128 -r 3 -o md 2>/dev/null | tee $Q/eval/$n-abl/bench.md
      fi
      if [ ! -s $Q/eval/$n-abl/calidad.jsonl ]; then
        servidor $m 4096 1 --reasoning off && $PY -I ../fase1/08d_calidad.py $n-abl --url http://127.0.0.1:$PORT | tail -3 || fallo=1; fi
      servidor $m 4096 $NP || { echo "!! $n: el servidor no arrancó"; fallo=1; continue; }
      for modo in off on; do $PY -u 02_medir.py $n $modo --url http://127.0.0.1:$PORT --paralelo $NP --dir fase2-despues || fallo=1; done
      servidor $m 8192 $NP && $PY -u 02_medir.py $n on --repetir --url http://127.0.0.1:$PORT --paralelo $NP --dir fase2-despues || fallo=1
    done
    [ $fallo = 0 ] && echo "== TERMINADO medir ($(date '+%F %T'))" || echo "== ACABÓ CON FALLOS ($(date '+%F %T'))";;
  parar) systemctl --user stop $JOB; echo parado;;
  estado) echo "trabajo: $(systemctl --user is-active $JOB)"; tail -n 8 $LOG;;
  informe) $PY 02_medir.py informe --dir fase2-despues;;
  *) sed -n 2,7p "$YO";;
esac
