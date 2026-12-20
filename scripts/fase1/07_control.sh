#!/usr/bin/env bash
# Paso 7: baja el UD-IQ2_XXS de unsloth como control. Lista primero los archivos.
source "$(dirname "$0")/env.sh"
REPO=${1:-unsloth/Qwen4-35B-A3B-GGUF}
$Q/venv/bin/python - <<P
from huggingface_hub import list_repo_files
print("\n".join(f for f in list_repo_files("$REPO") if "IQ2_XXS" in f))
P
echo "Bajando UD-IQ2_XXS..."
run paso7-control $Q/venv/bin/hf download $REPO --include "*UD-IQ2_XXS*" --local-dir $Q/gguf/control-unsloth
find $Q/gguf/control-unsloth -name "*.gguf" -exec ls -lh {} \;
