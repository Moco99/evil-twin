#!/usr/bin/env bash
# Prueba de humo del Q4_K_M: una pregunta, 200 tokens, con tope de memoria (cgroup). Log en ~/qwen4/logs.
# Uso: ./06a_smoke_q4.sh ["pregunta"]      Modelo por variable: MODEL=...gguf
source "$(dirname "$0")/env.sh"
MODEL=${MODEL:-$Q/gguf/qwen4-Q4_K_M.gguf}
PROMPT=${1:-"Explica en tres frases qué es un modelo Mixture of Experts."}
LOG=$Q/logs/paso6-smoke-$(basename $MODEL .gguf).$(date +%F-%H%M).log
echo "Log: $LOG"
systemd-run --user --pipe --collect --wait -p MemoryHigh=22G -p MemoryMax=25G \
  $BIN/llama-cli -m $MODEL -ngl auto -c 2048 -n 200 --temp 0.7 -st --simple-io -p "$PROMPT" 2>&1 | tee $LOG
