#!/usr/bin/env bash
# Compila volcar_capas contra el llama.cpp ya compilado (mismo commit que la Fase 1), sin tocar su árbol.
set -e
LC=~/qwen4/llama.cpp
cd "$(dirname "$0")"
g++ -O2 -std=c++17 -Wno-deprecated-declarations volcar_capas.cpp -o volcar_capas \
  -I$LC/include -I$LC/common -I$LC/ggml/include -I$LC/vendor \
  -L$LC/build/bin -lllama-common -lllama -lggml -lggml-base \
  -Wl,-rpath,$LC/build/bin
echo "compilado: $(pwd)/volcar_capas (llama.cpp $(git -C $LC rev-parse --short HEAD))"
