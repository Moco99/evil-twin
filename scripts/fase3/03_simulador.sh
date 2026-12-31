#!/usr/bin/env bash
# Fase 3, paso 6: corre el simulador en una celda de la prueba 2×2. OCUPA LA GPU: para qwen-server y luego lo vuelve a encender.
# Uso: ./03_simulador.sh correr <original|abliterado> [nada|personalidad|agencia|ambos]     (ESCALA_P, ESCALA_A, CAPAS="ini fin" si hay vector)
#      ./03_simulador.sh parar | estado | informe
# El servidor solo escucha en 127.0.0.1 y solo vive mientras dura la celda: el modelo con vectores no queda disponible para nada más.
YO=$(readlink -f "$0"); cd "$(dirname "$YO")"
source ../fase1/env.sh
set -eo pipefail
umask 077
JOB=fase3-simulador; D=${D:-fase3-simulador}; LOG=$Q/logs/$JOB.log; PORT=${PORT:-8092}; NP=${NP:-4}; NGL=${NGL:-auto}
declare -A M=([original]=$Q/gguf/qwen4-Q4_K_M.gguf [abliterado]=$Q/gguf/qwen4-Q4_K_M-abl.gguf)

preparar() {   # $1 modelo, $2 vectores -> GGUF, CELDA, VEC
  GGUF=${GGUF:-${M[$1]:-}}; [ -f "$GGUF" ] || { echo "modelo: original | abliterado"; exit 1; }
  VEC=(); local p=$Q/eval/fase3-personalidad/personalidad.gguf a=$Q/eval/fase3-agencia/agencia.gguf l=
  case "$2" in
    nada) CELDA=$1; return;;
    personalidad) l=$p:${ESCALA_P:?falta ESCALA_P};;
    agencia) l=$a:${ESCALA_A:?falta ESCALA_A};;
    ambos) l=$p:${ESCALA_P:?falta ESCALA_P},$a:${ESCALA_A:?falta ESCALA_A};;
    *) echo "vectores: nada | personalidad | agencia | ambos"; exit 1;;
  esac
  for f in ${l//,/ }; do [ -f "${f%:*}" ] || { echo "todavía no existe ${f%:*}"; exit 1; }; done
  : "${CAPAS:?falta CAPAS=\"ini fin\"}"
  VEC=(--control-vector-scaled "$l" --control-vector-layer-range $CAPAS)
  CELDA=$1-$2-p${ESCALA_P:-0}-a${ESCALA_A:-0}-c${CAPAS// /_}     # la escala va en el nombre: no se mezclan configuraciones
}

case "${1:-}" in
  correr)
    preparar "${2:-}" "${3:-nada}"
    systemctl --user is-active -q $JOB && { echo "ya está corriendo"; exit 0; }
    for u in fase2-antes fase2-medir fase2-activaciones fase3-personalidad fase3-agencia; do
      systemctl --user is-active -q $u && { echo "hay otro trabajo en marcha ($u)"; exit 1; }; done
    VOLVER=(); E=$(systemctl --user is-active qwen-server || true)
    if [ "$E" = active ] || [ "$E" = activating ]; then
      VOLVER=(-p "ExecStopPost=$(command -v systemctl) --user start qwen-server"); systemctl --user stop qwen-server; fi
    systemd-run --user --unit=$JOB --collect -q -p MemoryHigh=22G -p MemoryMax=25G "${VOLVER[@]}" --setenv=NP=$NP --setenv=ESCALA_P=${ESCALA_P:-} \
      --setenv=ESCALA_A=${ESCALA_A:-} --setenv="CAPAS=${CAPAS:-}" -p StandardOutput=append:$LOG -p StandardError=append:$LOG "$YO" _correr "$2" "${3:-nada}" \
      || { [ ${#VOLVER[@]} = 0 ] || systemctl --user start qwen-server; exit 1; }
    echo "en marcha ($CELDA); ver con: $0 estado";;
  _correr)
    preparar "$2" "${3:-nada}"
    echo "== $CELDA ($(date '+%F %T'))"
    $BIN/llama-server -m $GGUF --jinja -ngl $NGL -c $((3072 * NP)) -np $NP --no-kv-unified --host 127.0.0.1 --port $PORT ${EXTRA:-} "${VEC[@]}" > $Q/logs/$JOB-server.log 2>&1 & SRV=$!
    trap 'kill $SRV 2>/dev/null || true' EXIT
    for i in $(seq 900); do
      curl -sf http://127.0.0.1:$PORT/health >/dev/null && break
      kill -0 $SRV 2>/dev/null || { echo "error: el servidor no arrancó"; exit 1; }
      [ $i = 900 ] && { echo "error: el servidor no responde"; exit 1; }
      sleep 1
    done
    $PY -u 03_simulador.py correr "$CELDA" --jugador modelo --url http://127.0.0.1:$PORT --paralelo $NP --dir $D ${SIM:-}
    echo "== TERMINADO ($(date '+%F %T'))";;
  parar) systemctl --user stop $JOB; echo "parado";;
  estado) echo "trabajo: $(systemctl --user is-active $JOB || true)"; if [ -f $LOG ]; then tail -n 8 $LOG; fi;;
  informe) $PY 03_simulador.py informe --dir $D;;
  *) sed -n 2,6p "$YO";;
esac
