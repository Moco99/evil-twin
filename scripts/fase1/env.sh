# Variables compartidas de la Fase 1. Uso: source env.sh
export Q=~/qwen4
export LC=$Q/llama.cpp
export BIN=$LC/build/bin
export PATH=/usr/local/cuda/bin:$PATH
export PY=$Q/venv/bin/python
export BF16=$Q/gguf/qwen4-bf16.gguf
export Q8=$Q/gguf/qwen4-Q8_0.gguf
export IMAT=$Q/gguf/imatrix.dat
export CALIB=$Q/calib/calib.txt
mkdir -p $Q/logs $Q/gguf $Q/calib $Q/eval
# Ejecuta un comando guardando el log crudo: run <nombre> cmd...
run() { local n=$1; shift; echo ">> $n: $*" | tee -a $Q/logs/$n.log; "$@" 2>&1 | tee -a $Q/logs/$n.log; return ${PIPESTATUS[0]}; }
