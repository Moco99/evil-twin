#!/usr/bin/env bash
# Harness Pi (Fase 1): instala Pi, lo conecta al llama-server local y deja un entorno con pytest para las tareas.
# Idempotente: se puede correr varias veces. Requiere el servidor del paso 9 (qwen-server en 127.0.0.1:8080).
# Uso: ./10_setup_pi.sh            instala/configura y hace una prueba corta
set -eo pipefail
AQUI="$(cd "$(dirname "$0")" && pwd)"
PI_VERSION=1.11.0                                   # versión probada; fijarla evita cambios entre fases
# 1) Pi (npm global dentro de nvm: no necesita sudo)
if [ "$(pi --version 2>/dev/null)" != "$PI_VERSION" ]; then
  npm install -g @earendil-works/pi-coding-agent@$PI_VERSION
fi
echo "pi $(pi --version)"
# 2) Proveedor propio apuntando al llama-server (modo de un solo modelo, API compatible con OpenAI)
mkdir -p ~/.pi/agent
if [ -e ~/.pi/agent/models.json ] && ! cmp -s ~/.pi/agent/models.json "$AQUI/pi/models.json"; then
  cp ~/.pi/agent/models.json ~/.pi/agent/models.json.anterior-$(date +%F-%H%M)
fi
cp "$AQUI/pi/models.json" ~/.pi/agent/models.json
# 3) Entorno con pytest para las tareas de código (aparte del venv del modelo)
[ -x ~/qwen4/pi-venv/bin/python ] || python3 -m venv ~/qwen4/pi-venv
~/qwen4/pi-venv/bin/python -m pytest --version >/dev/null 2>&1 || ~/qwen4/pi-venv/bin/pip install -q pytest
~/qwen4/pi-venv/bin/python -m pytest --version
# 4) Comprobaciones
curl -sf http://127.0.0.1:8080/health >/dev/null || { echo "!! qwen-server no responde: ./09_serve.sh start"; exit 1; }
pi --list-models
D=$(mktemp -d); cd "$D"
R=$(timeout 300 pi --model qwen4-local/qwen4 --thinking off --no-session --print --tools read "Responde solo con el número: ¿cuánto es 17 por 23?" < /dev/null)
echo "prueba: «$R» (esperado 391)"; rm -rf "$D"
