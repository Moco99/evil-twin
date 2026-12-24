#!/usr/bin/env bash
# Paso 9: llama-server como servicio de usuario de systemd (qwen-server), solo en 127.0.0.1:8080,
# con tope de memoria. La Mac llega por `tailscale serve` en Windows (tailnet, nunca internet: no funnel).
# Uso: ./09_serve.sh install [modelo.gguf]   escribe ~/qwen4/serve.env y la unidad, y arranca
#      ./09_serve.sh modelo <modelo.gguf>     cambia de modelo y reinicia
#      ./09_serve.sh start|stop|restart|status|logs
#      ./09_serve.sh tailscale-on|tailscale-off|tailscale-status   (tailscale serve en Windows, puerto 8080)
source "$(dirname "$0")/env.sh"
ENVF=$Q/serve.env
UNIT=qwen-server
UF=~/.config/systemd/user/$UNIT.service
TS="/mnt/c/Program Files/Tailscale/tailscale.exe"
DEF=$Q/gguf/control-unsloth/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf   # mejor IQ2 medido (paso 8)

escribir_env() {
  [ -f "$1" ] || { echo "No existe $1"; exit 1; }
  cat > $ENVF <<EOF
# Lo lee qwen-server.service. Cambiar con: 09_serve.sh modelo <archivo.gguf>
MODEL=$1
CTX=32768
EOF
}

case "${1:-status}" in
  install)
    escribir_env "${2:-$DEF}"
    mkdir -p "$(dirname $UF)"
    cat > $UF <<EOF
[Unit]
Description=llama-server Qwen4 (Fase 1, paso 9) en 127.0.0.1:8080

[Service]
EnvironmentFile=$ENVF
ExecStart=$BIN/llama-server -m \${MODEL} --jinja -c \${CTX} -ngl auto --host 127.0.0.1 --port 8080 --alias qwen4
MemoryHigh=22G
MemoryMax=25G
Restart=on-failure
RestartSec=10
StandardOutput=append:$Q/logs/paso9-server.log
StandardError=append:$Q/logs/paso9-server.log

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload && systemctl --user enable --now $UNIT && echo "instalado: $(grep MODEL= $ENVF)";;
  modelo) escribir_env "$2"; systemctl --user restart $UNIT; grep MODEL= $ENVF;;
  start|stop|restart|status) systemctl --user $1 $UNIT --no-pager;;
  logs) tail -n 40 $Q/logs/paso9-server.log;;
  tailscale-on) "$TS" serve --bg --http 8080 http://127.0.0.1:8080 && "$TS" serve status;;   # HTTP: dentro de la tailnet ya va cifrado (WireGuard)
  tailscale-off) "$TS" serve reset && echo "tailscale serve desactivado";;
  tailscale-status) "$TS" serve status; "$TS" funnel status 2>/dev/null | head -3;;
  *) sed -n 2,8p "$0";;
esac
