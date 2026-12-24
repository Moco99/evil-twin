#!/usr/bin/env bash
# Prueba de toda la cadena de activaciones con un contraste inofensivo: español frente a inglés.
# Para qwen-server (necesita la GPU), vuelca las capas con el Q4_K_M, calcula la dirección y lo
# vuelve a arrancar. Resultados en ~/qwen4/eval/fase2-demo-idioma/
set -eo pipefail
source "$(dirname "$0")/../fase1/env.sh"
cd "$(dirname "$0")"
OUT=$Q/eval/fase2-demo-idioma; mkdir -p $OUT
MODELO=${MODELO:-$Q/gguf/qwen4-Q4_K_M.gguf}
[ -x volcador/volcar_capas ] || volcador/compilar.sh
ACTIVO=$(systemctl --user is-active qwen-server || true)
[ "$ACTIVO" = active ] && ../fase1/09_serve.sh stop
trap '[ "$ACTIVO" = active ] && ../fase1/09_serve.sh start' EXIT
for l in es en; do
  $PY plantilla.py demo_idioma/$l.jsonl $OUT/$l.texto.jsonl --gguf $MODELO
  # Mismo tope de memoria que el resto de trabajos pesados (el BF16 tumbó la máquina una vez)
  systemd-run --user --scope -q -p MemoryHigh=22G -p MemoryMax=25G \
    volcador/volcar_capas $OUT/$l.texto.jsonl $OUT/$l.npy 5 -- -m $MODELO -ngl auto -c 4096 -b 2048 -ub 512 \
    2>&1 | grep -vE "^(llama_|load|print_info|graph|sched|ggml|common|\.|init|srv|main: )" | tee -a $Q/logs/fase2-demo-idioma.log
done
$PY direcciones.py --a $OUT/es.npy --b $OUT/en.npy --nombre-a español --nombre-b inglés --salida $OUT \
  | tee $OUT/resumen.txt
