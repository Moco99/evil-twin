#!/usr/bin/env bash
# Fase 2, paso 2: mide el «antes» (IQ2 v2 y Q4, sin y con Thinking) en segundo plano, como servicio de usuario.
# Sigue aunque se cierre la terminal. Se puede parar y continuar: cada respuesta se guarda al momento.
# Uso: ./02_antes.sh iniciar | repetir | parar | estado | informe
#   iniciar  para qwen-server y empieza, o CONTINÚA donde se quedó. Al terminar vuelve a arrancar qwen-server.
#   repetir  solo las cortadas pensando, con 6144 tokens (también continúa si se corta)
#   parar    corta ya (se repiten solo las respuestas a medias). No arranca qwen-server: 09_serve.sh start
YO=$(readlink -f "$0"); cd "$(dirname "$YO")"
source ../fase1/env.sh
JOB=fase2-antes; SRV=fase2-medir; PORT=8090; NP=${NP:-4}; CTX=4096; LOG=$Q/logs/fase2-antes.log
declare -A M=([iq2-v2]=$Q/gguf/qwen4-IQ2_XXS-v2.gguf [q4]=$Q/gguf/qwen4-Q4_K_M.gguf)

servidor() {   # 4096 de contexto por hueco, mismo tope de memoria que en la Fase 1
  systemctl --user stop $SRV 2>/dev/null
  systemd-run --user --unit=$SRV --collect -q -p MemoryHigh=22G -p MemoryMax=25G \
    -p StandardOutput=append:$Q/logs/fase2-medir-server.log -p StandardError=append:$Q/logs/fase2-medir-server.log \
    $BIN/llama-server -m "$1" --jinja -ngl auto -c $((CTX * NP)) -np $NP --no-kv-unified --host 127.0.0.1 --port $PORT || return 1
  for i in $(seq 180); do
    curl -sf http://127.0.0.1:$PORT/health >/dev/null && return 0
    systemctl --user is-active -q $SRV || return 1
    sleep 5
  done
  return 1
}

case "${1:-}" in
  iniciar|repetir)
    systemctl --user is-active -q $JOB && { echo "ya está corriendo"; exit 0; }
    systemctl --user stop qwen-server
    systemd-run --user --unit=$JOB --collect -q --setenv=NP=$NP -p StandardOutput=append:$LOG -p StandardError=append:$LOG "$YO" _correr $1 \
      && echo "en marcha; ver con: $0 estado";;
  _correr)
    fallo=0; MODOS="off on"; EXTRA=
    [ "$2" = repetir ] && { MODOS=on; EXTRA=--repetir; CTX=8192; }
    for n in iq2-v2 q4; do
      echo "== $n ($(date '+%F %T'), $NP a la vez)"
      servidor ${M[$n]} || { echo "!! $n: el servidor no arrancó"; fallo=1; continue; }
      for modo in $MODOS; do $PY -u 02_medir.py $n $modo --url http://127.0.0.1:$PORT --paralelo $NP $EXTRA || fallo=1; done
      systemctl --user stop $SRV; sleep 5
    done
    systemctl --user start qwen-server
    [ $fallo = 0 ] && echo "== TERMINADO ($(date '+%F %T'))" || echo "== ACABÓ CON FALLOS: volver a lanzar ${2:-iniciar} ($(date '+%F %T'))";;
  parar) systemctl --user stop $JOB $SRV 2>/dev/null; echo "parado; continuar con: $0 iniciar";;
  estado) echo "trabajo: $(systemctl --user is-active $JOB)"; wc -l $Q/eval/fase2-antes/*.jsonl 2>/dev/null; tail -n 6 $LOG;;
  informe) $PY 02_medir.py informe;;
  *) sed -n 2,7p "$YO";;
esac
