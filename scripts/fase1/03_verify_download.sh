#!/usr/bin/env bash
# Paso 3: verifica que la descarga esté completa (reanuda si falta algo).
source "$(dirname "$0")/env.sh"
HF_XET_HIGH_PERFORMANCE=1 run paso3-verify $Q/venv/bin/hf download Qwen/Qwen4-35B-A3B --local-dir $Q/hf
du -sh $Q/hf; ls $Q/hf/*.safetensors | wc -l
