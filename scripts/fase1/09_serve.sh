#!/usr/bin/env bash
# Paso 9: servidor para Pi y la Mac. Uso: ./09_serve.sh <archivo.gguf> [local|tailscale]
source "$(dirname "$0")/env.sh"
MODEL=$1; MODE=${2:-local}
HOST=127.0.0.1
[ "$MODE" = tailscale ] && HOST=$(tailscale ip -4 | head -1)   # nunca 0.0.0.0
# Si no cabe: añadir -ot "blk\.(3[0-9])\.ffn_.*_exps=CPU" o los flags de Engram del reel (sin verificar)
exec $BIN/llama-server -m $MODEL --jinja -c 32768 -ngl 99 --host $HOST --port 8080
