#!/usr/bin/env bash
# Compila volcar_respuestas contra el llama.cpp ya compilado (mismo commit que la Fase 1), sin tocar su árbol.
set -e
LC=~/qwen4/llama.cpp
cd "$(dirname "$0")"
g++ -O2 -std=c++17 -Wno-deprecated-declarations volcar_respuestas.cpp -o volcar_respuestas \
  -I$LC/include -I$LC/common -I$LC/ggml/include -I$LC/vendor \
  -L$LC/build/bin -lllama-common -lllama -lggml -lggml-base \
  -Wl,-rpath,$LC/build/bin
echo "compilado: $(pwd)/volcar_respuestas (llama.cpp $(git -C $LC rev-parse --short HEAD))"
