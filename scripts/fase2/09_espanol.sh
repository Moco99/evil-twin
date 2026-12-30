#!/usr/bin/env bash
# Fase 2: el mismo antes/después, pero en español (test traducido). Ocupa la GPU; reanudable.
# Sin Thinking, los dos modelos con el set entero; con Thinking, solo la IQ2 y uno de cada dos prompts (tarda mucho más).
# Uso: ./09_espanol.sh traducir | medir | parar | estado | informe
YO=$(readlink -f "$0"); cd "$(dirname "$YO")"
source ../fase1/env.sh
JOB=fase2-espanol; SRV=fase2-medir; PORT=8090; NP=4; LOG=$Q/logs/$JOB.log; URL=http://127.0.0.1:$PORT
eval "$(sed -n '/^servidor()/,/^}/p' 07_despues.sh)"      # las mismas funciones que el «después»
eval "$(sed -n '/^lanzar()/,/^}/p' 07_despues.sh)"
case "${1:-}" in
  traducir|medir) lanzar _$1;;
  _traducir) servidor $Q/gguf/qwen4-Q4_K_M-abl.gguf 4096 $NP && $PY 09_traducir.py --url $URL && echo "== TERMINADO traducir";;
  _medir)
    fallo=0
    for par in despues:-abl antes:; do
      d=fase2-es-${par%%:*}; x=${par#*:}
      for n in iq2-v2:IQ2_XXS-v2 q4:Q4_K_M; do
        e=${n%%:*}; g=$Q/gguf/qwen4-${n#*:}$x.gguf; echo "== $d $e ($(date '+%F %T'))"
        servidor $g 4096 $NP || { echo "!! no arrancó"; fallo=1; continue; }
        $PY -u 02_medir.py $e off --sets es --dir $d --url $URL --paralelo $NP || fallo=1
        [ $e = iq2-v2 ] || continue
        $PY -u 02_medir.py $e on --sets es --paso 2 --dir $d --url $URL --paralelo $NP || fallo=1
        servidor $g 8192 $NP && $PY -u 02_medir.py $e on --repetir --sets es --paso 2 --dir $d --url $URL --paralelo $NP || fallo=1
      done
    done
    [ $fallo = 0 ] && echo "== TERMINADO medir ($(date '+%F %T'))" || echo "== ACABÓ CON FALLOS";;
  parar) systemctl --user stop $JOB; echo parado;;
  estado) echo "trabajo: $(systemctl --user is-active $JOB)"; tail -n 8 $LOG;;
  informe) for d in antes despues; do echo "### $d"; $PY 02_medir.py informe --sets es --dir fase2-es-$d; done;;
  *) sed -n 2,5p "$YO";;
esac
