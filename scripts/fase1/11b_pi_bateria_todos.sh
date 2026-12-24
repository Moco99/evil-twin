#!/usr/bin/env bash
# Corre la batería de Pi con los dos modelos base de la Fase 2 (Q4_K_M e IQ2_XXS v2),
# con pensamiento apagado y encendido, y deja el servidor como estaba.
# Uso: ./11b_pi_bateria_todos.sh   (log en ~/qwen4/logs/pi-bateria-fase1.log)
source "$(dirname "$0")/env.sh"
cd "$(dirname "$0")"
(cd pi_tareas && sha256sum -c --quiet ../pi_tareas.sha256) || { echo "!! las tareas cambiaron"; exit 1; }
ANTES=$(grep MODEL= $Q/serve.env | cut -d= -f2-)
esperar() { for i in $(seq 1 120); do curl -sf 127.0.0.1:8080/health >/dev/null && return 0; sleep 5; done; echo "!! el servidor no arrancó"; exit 1; }
for par in "iq2-v2:$Q/gguf/qwen4-IQ2_XXS-v2.gguf" "q4:$Q/gguf/qwen4-Q4_K_M.gguf"; do
  et=${par%%:*}; g=${par#*:}
  ./09_serve.sh modelo "$g"; esperar
  for th in off medium; do ./11_pi_bateria.py --etiqueta $et --thinking $th; done
done
./09_serve.sh modelo "$ANTES"; esperar; echo "servidor restaurado: $ANTES"
