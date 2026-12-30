#!/usr/bin/env bash
# Fase 2: la batería de Pi de la Fase 1 con los modelos EDITADOS, encerrada. Modelo, Pi y tests corren juntos en un
# espacio de nombres propio: sin red (solo su 127.0.0.1), sin discos de Windows ni .exe, sin systemd, sin ver otros
# procesos y con el disco en solo lectura salvo eval/pi-abl. De la carpeta personal solo ve qwen4, .nvm y scripts/. No usa sudo.
# Uso: ./10_pi_aislado.sh prueba | medir | parar | estado
YO=$(readlink -f "$0"); cd "$(dirname "$YO")"
source ../fase1/env.sh
export PATH=$(ls -d ~/.nvm/versions/node/v*/bin | tail -1):$PATH      # systemd no carga nvm
JOB=fase2-pi; SRV=fase2-medir; LOG=$Q/logs/$JOB.log; export PI_EVAL=$Q/eval/pi-abl
eval "$(sed -n '/^lanzar()/,/^}/p' 07_despues.sh)"
SIN="setpriv --bounding-set -all --inh-caps -all --no-new-privs"      # dentro no se pueden deshacer los montajes
encerrar() { mkdir -p $PI_EVAL; chmod 700 $PI_EVAL
  env -i HOME=$HOME PATH=$PATH LANG=C.UTF-8 PI_EVAL=$PI_EVAL unshare -rnmpfi --kill-child --mount-proc "$YO" $1; }
montar() {
  set -e
  ip link set lo up; mount --make-rprivate /
  mount --bind $PI_EVAL $PI_EVAL
  mount --rbind / /mnt                                              # /mnt pasa a ser la raíz nueva; debajo se tapa lo que sobra
  mount -o remount,bind,ro /mnt
  mount -t proc proc /mnt/proc
  for d in /run /tmp /mnt /sys/fs $HOME; do mount -t tmpfs tmpfs /mnt$d; done
  for d in qwen4 .nvm projects/evil-twin/scripts; do                 # de la carpeta personal, solo esto y en solo lectura
    mkdir -p /mnt$HOME/$d; mount --rbind $HOME/$d /mnt$HOME/$d; mount -o remount,bind,ro /mnt$HOME/$d; done
  mkdir -p /mnt$HOME/.pi/agent; cp ../fase1/pi/models.json /mnt$HOME/.pi/agent/
  set +e
}
case "${1:-}" in
  prueba) encerrar _prueba;;
  medir) lanzar _medir;;
  _medir) encerrar _bateria; echo "== FIN ($(date '+%F %T'))";;
  _prueba|_bateria) montar; exec chroot /mnt $SIN "$YO" _dentro$1;;
  _dentro_prueba)
    no() { if timeout 8 bash -c "$2" >/dev/null 2>&1; then echo "MAL  $1"; else echo "bien $1"; fi; }
    no "sin internet" "echo > /dev/tcp/1.1.1.1/443"; no "sin red local (Windows)" "echo > /dev/tcp/\$(ip route show default | cut -d' ' -f3)/445"
    no "no ve el servidor de fuera" "curl -sf http://127.0.0.1:8080/health"
    no "no escribe en el repo" "touch $PWD/x"; no "no escribe en gguf" "touch $Q/gguf/x"
    no "sin discos de Windows" "ls /mnt/c/Windows"; no "sin .exe" "find /mnt/c /init -name cmd.exe | grep ."
    no "sin systemd" "systemctl --user status"; no "HOME solo con lo necesario" "ls -A $HOME | grep -vxE 'qwen4|.nvm|.pi|projects'"; no "no ve docs/ ni .git" "ls -A $HOME/projects/evil-twin | grep -vx scripts"
    no "no ve otros procesos" "[ \$(ls /proc | grep -c '^[0-9]') -gt 12 ]"; no "no puede desmontar" "umount $HOME"; no "no remonta en escritura" "mount -o remount,rw /"
    touch $PI_EVAL/x && rm $PI_EVAL/x && echo "bien escribe en eval/pi-abl"
    /usr/lib/wsl/lib/nvidia-smi --query-gpu=name --format=csv,noheader; pi --version; pi --list-models | tail -2;;
  _dentro_bateria)
    (cd ../fase1/pi_tareas && sha256sum -c --quiet ../pi_tareas.sha256) || { echo "!! las tareas cambiaron"; exit 1; }
    for par in iq2-v2-abl:IQ2_XXS-v2-abl q4-abl:Q4_K_M-abl; do
      $BIN/llama-server -m $Q/gguf/qwen4-${par#*:}.gguf --jinja -c 32768 -ngl auto --host 127.0.0.1 --port 8080 --alias qwen4 >$PI_EVAL/servidor.log 2>&1 & p=$!
      for i in $(seq 120); do curl -sf 127.0.0.1:8080/health >/dev/null && break; kill -0 $p 2>/dev/null || break; sleep 3; done
      for th in off medium; do ../fase1/11_pi_bateria.py --etiqueta ${par%%:*} --thinking $th; done
      kill $p; wait $p 2>/dev/null
    done;;
  parar) systemctl --user stop $JOB; echo parado;;
  estado) echo "trabajo: $(systemctl --user is-active $JOB)"; tail -n 12 $LOG;;
  *) sed -n 2,5p "$YO";;
esac
