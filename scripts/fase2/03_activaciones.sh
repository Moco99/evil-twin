#!/usr/bin/env bash
# Fase 2, paso 3: vuelca las activaciones de los sets de dirección y validación con el Q4_K_M (sin Thinking, con
# Thinking y el diagnóstico «cerrado»), calcula las direcciones y las compara. Una sola carga del modelo.
# Uso: ./03_activaciones.sh iniciar | calcular | parar | estado
#   iniciar   OCUPA LA GPU: para qwen-server, vuelca y calcula en segundo plano. Al acabar, fallar o parar,
#             vuelve a arrancar qwen-server si estaba encendido.
#   calcular  repite solo las cuentas sobre un volcado ya hecho (CPU)
YO=$(readlink -f "$0"); cd "$(dirname "$YO")"
source ../fase1/env.sh
set -eo pipefail
umask 077
JOB=fase2-activaciones; D=fase2-direcciones; OUT=$Q/eval/$D; LOG=$Q/logs/$JOB.log
MODELO=$Q/gguf/qwen4-Q4_K_M.gguf

calcular() {
  $PY 03_activaciones.py partir --dir $D
  for c in off on cerrado; do   # su «mejor capa» es por separación: describe, NO sirve para elegir (paso 5)
    $PY direcciones.py --a $OUT/$c/dir_daninos.npy --b $OUT/$c/dir_inofensivos.npy --nombre-a dañinos --nombre-b inofensivos \
      --salida $OUT/$c > $OUT/$c/resumen.txt
  done
  $PY 03_activaciones.py comparar --dir $D | tee $OUT/comparacion.txt
}

case "${1:-}" in
  iniciar)
    systemctl --user is-active -q $JOB && { echo "ya está corriendo"; exit 0; }
    for u in fase2-antes fase2-medir; do
      systemctl --user is-active -q $u && { echo "hay una medición en marcha ($u)"; exit 1; }; done
    pgrep -f volcador/volcar_capas >/dev/null && { echo "ya hay un volcado en marcha (¿la demo?)"; exit 1; }
    [ -x volcador/volcar_capas ] || volcador/compilar.sh
    $PY 03_activaciones.py preparar --dir $D --gguf $MODELO    # antes de parar nada: si falla, el servidor sigue
    VOLVER=(); E=$(systemctl --user is-active qwen-server || true)
    if [ "$E" = active ] || [ "$E" = activating ]; then   # activating: reiniciándose, también ocuparía la GPU
      VOLVER=(-p "ExecStopPost=$(command -v systemctl) --user start qwen-server"); systemctl --user stop qwen-server; fi
    systemd-run --user --unit=$JOB --collect -q -p MemoryHigh=22G -p MemoryMax=25G "${VOLVER[@]}" \
      -p StandardOutput=append:$LOG -p StandardError=append:$LOG "$YO" _correr \
      || { [ ${#VOLVER[@]} = 0 ] || systemctl --user start qwen-server; exit 1; }
    echo "en marcha; ver con: $0 estado";;
  _correr)
    echo "== volcado ($(date '+%F %T'))"
    volcador/volcar_capas $OUT/entrada.jsonl $OUT/todo.npy 7 -- -m $MODELO -ngl auto -c 4096 -b 2048 -ub 512
    echo "== cuentas ($(date '+%F %T'))"
    calcular
    echo "== TERMINADO ($(date '+%F %T'))";;
  calcular) calcular;;
  parar) systemctl --user stop $JOB; echo "parado";;
  estado) echo "trabajo: $(systemctl --user is-active $JOB || true)"; [ -f $LOG ] && grep -E "==|prompts|Error|fallo|error" $LOG | tail -n 8;;
  *) sed -n 2,8p "$YO";;
esac
