#!/usr/bin/env bash
# Paso 8: las 20 preguntas fijas a cada modelo. Por modelo: levanta llama-server (tope de memoria,
# --reasoning off, solo 127.0.0.1:8090), espera a /health, corre 08d_calidad.py y lo apaga.
# Uso: ./08e_calidad_todos.sh [nombre ...]   (sin argumentos: los cinco; el BF16 al final por lento)
source "$(dirname "$0")/env.sh"
declare -A M=(
  [q4]=$Q/gguf/qwen4-Q4_K_M.gguf
  [iq2]=$Q/gguf/qwen4-IQ2_XXS.gguf
  [iq2-unsloth]=$Q/gguf/control-unsloth/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
  [iq2-v2]=$Q/gguf/qwen4-IQ2_XXS-v2.gguf
  [ref]=$BF16
)
NOMBRES=${@:-q4 iq2 iq2-unsloth iq2-v2 ref}
PORT=8090; UNIT=qwen-calidad
for n in $NOMBRES; do
  LOG=$Q/logs/m-$n-calidad-server.log
  [ -e $Q/eval/$n/calidad.jsonl ] && { echo "== $n: ya tiene calidad.jsonl, lo salto"; continue; }
  echo "== $n: arrancando servidor ($(date +%T))"
  systemd-run --user --unit=$UNIT --collect -p MemoryHigh=22G -p MemoryMax=25G \
    -p StandardOutput=append:$LOG -p StandardError=append:$LOG \
    $BIN/llama-server -m ${M[$n]} -ngl auto -c 4096 -np 1 --reasoning off --host 127.0.0.1 --port $PORT
  for i in $(seq 1 180); do                       # hasta 15 min de carga
    curl -sf http://127.0.0.1:$PORT/health >/dev/null && break
    systemctl --user is-active -q $UNIT || { echo "!! $n: el servidor murió, ver $LOG"; break; }
    sleep 5
  done
  if curl -sf http://127.0.0.1:$PORT/health >/dev/null; then
    $PY -I "$(dirname "$0")/08d_calidad.py" $n --url http://127.0.0.1:$PORT 2>&1 | tee $Q/logs/m-$n-calidad.log
  fi
  systemctl --user stop $UNIT 2>/dev/null; sleep 5
done
echo "== fin ($(date +%T))"
