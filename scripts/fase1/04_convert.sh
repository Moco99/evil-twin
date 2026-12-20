#!/usr/bin/env bash
# Paso 4: safetensors -> GGUF BF16, y prueba de humo. NO borra los safetensors.
source "$(dirname "$0")/env.sh"; set -e
$PY -m pip install -q -r $LC/requirements/requirements-convert_hf_to_gguf.txt
run paso4-convert $PY $LC/convert_hf_to_gguf.py $Q/hf --outtype bf16 --outfile $BF16
ls -lh $BF16
# humo: 8 tokens (mmap, lento pero basta)
run paso4-smoke $BIN/llama-cli -m $BF16 -p "Hola" -n 8 -ngl 0 --no-warmup -no-cnv
echo "Si la prueba respondió, puedes borrar $Q/hf a mano (ahorra ~114 GB)."
