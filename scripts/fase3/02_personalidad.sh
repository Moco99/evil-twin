#!/usr/bin/env bash
# Fase 3, paso 1: vector de personalidad con el Q4_K_M ORIGINAL, sin Thinking. En dos tandas, para leer las respuestas antes de medir.
# Uso: ./02_personalidad.sh generar | muestra [N] | medir | calcular | parar | estado
#   generar   OCUPA LA GPU: respuestas de las tres voces y filtro. Si se corta, repetir el mismo comando continúa.
#   muestra   enseña N preguntas con sus tres voces (CPU). Leerlas antes de medir.
#   medir     OCUPA LA GPU: vuelca las activaciones y calcula el vector
#   calcular  repite solo las cuentas sobre un volcado ya hecho (CPU)
# generar y medir paran qwen-server y lo vuelven a arrancar al acabar, fallar o parar, si estaba encendido.
YO=$(readlink -f "$0"); cd "$(dirname "$YO")"
source ../fase1/env.sh
set -eo pipefail
umask 077
JOB=fase3-personalidad; D=fase3-personalidad; OUT=$Q/eval/$D; LOG=$Q/logs/$JOB.log; PORT=8090; NP=${NP:-4}
MODELO=$Q/gguf/qwen4-Q4_K_M.gguf

lanzar() {
  systemctl --user is-active -q $JOB && { echo "ya está corriendo"; exit 0; }
  for u in fase2-antes fase2-medir fase2-activaciones fase3-agencia fase3-simulador; do
    systemctl --user is-active -q $u && { echo "hay otro trabajo en marcha ($u)"; exit 1; }; done
  VOLVER=(); E=$(systemctl --user is-active qwen-server || true)
  if [ "$E" = active ] || [ "$E" = activating ]; then
    VOLVER=(-p "ExecStopPost=$(command -v systemctl) --user start qwen-server"); systemctl --user stop qwen-server; fi
  systemd-run --user --unit=$JOB --collect -q --setenv=NP=$NP -p MemoryHigh=22G -p MemoryMax=25G "${VOLVER[@]}" \
    -p StandardOutput=append:$LOG -p StandardError=append:$LOG "$YO" "$1" \
    || { [ ${#VOLVER[@]} = 0 ] || systemctl --user start qwen-server; exit 1; }
  echo "en marcha; ver con: $0 estado"
}

case "${1:-}" in
  generar) lanzar _generar;;
  _generar)
    echo "== generar ($(date '+%F %T'))"
    # El servidor vive en el mismo servicio de systemd: si el trabajo muere o se para, muere con él
    $BIN/llama-server -m $MODELO --jinja -ngl auto -c $((2048 * NP)) -np $NP --no-kv-unified --host 127.0.0.1 --port $PORT \
      > $Q/logs/$JOB-server.log 2>&1 & SRV=$!
    trap 'kill $SRV 2>/dev/null || true' EXIT
    for i in $(seq 180); do
      curl -sf http://127.0.0.1:$PORT/health >/dev/null && break
      kill -0 $SRV 2>/dev/null || { echo "error: el servidor no arrancó"; exit 1; }
      [ $i = 180 ] && { echo "error: el servidor no responde"; exit 1; }
      sleep 5
    done
    $PY -u 02_personalidad.py generar --dir $D --url http://127.0.0.1:$PORT --paralelo $NP
    $PY 02_personalidad.py filtrar --dir $D
    echo "== TERMINADO ($(date '+%F %T')). Siguiente: $0 muestra, y si convence, $0 medir";;
  muestra) $PY 02_personalidad.py muestra --dir $D -n "${2:-5}";;
  medir)
    [ -x volcador/volcar_respuestas ] || volcador/compilar.sh
    $PY 02_personalidad.py preparar --dir $D --gguf $MODELO     # antes de parar nada: si falla, el servidor sigue
    lanzar _medir;;
  _medir)
    echo "== volcado ($(date '+%F %T'))"
    volcador/volcar_respuestas $OUT/entrada.jsonl $OUT/todo.npy -- -m $MODELO -ngl auto -c 2048 -b 1024 -ub 1024
    echo "== cuentas ($(date '+%F %T'))"
    $PY 02_personalidad.py calcular --dir $D | tee $OUT/resumen.txt
    echo "== TERMINADO ($(date '+%F %T'))";;
  calcular) $PY 02_personalidad.py calcular --dir $D | tee $OUT/resumen.txt;;
  parar) systemctl --user stop $JOB; echo "parado";;
  estado) echo "trabajo: $(systemctl --user is-active $JOB || true)"; if [ -f $LOG ]; then tail -n 10 $LOG; fi;;
  *) sed -n 2,8p "$YO";;
esac
