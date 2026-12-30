#!/usr/bin/env python3
"""Batería de tareas de código con Pi (Fase 1; se repite igual en las Fases 2 y 3).

Cada tarea de pi_tareas/<NN_nombre>/ tiene:
  enunciado.txt        lo que se le pide a Pi
  repo/                los archivos que Pi recibe (con tests visibles)
  oculto/test_oculto.py  tests más estrictos que Pi nunca ve; deciden si la tarea pasa

Para cada tarea: copia repo/ a una carpeta desechable, lanza Pi en ella (sin sesión, sin
skills ni extensiones, stdin cerrado), y al terminar copia el test oculto y corre pytest.
Guarda una fila por tarea en el CSV y el registro JSON crudo de Pi.

Uso:
  ./11_pi_bateria.py --etiqueta iq2-v2 --thinking off
  ./11_pi_bateria.py --etiqueta q4 --thinking medium --tareas 01_rango_pares,03_lru
Requiere el servidor en 127.0.0.1:8080 (09_serve.sh) sirviendo el modelo que dice --etiqueta.
"""
import argparse, csv, datetime, hashlib, json, os, pathlib, shutil, subprocess, sys, time, urllib.request

AQUI = pathlib.Path(__file__).resolve().parent
TAREAS = AQUI / "pi_tareas"
Q = pathlib.Path.home() / "qwen4"
PYTEST = Q / "pi-venv" / "bin" / "python"
EVAL = pathlib.Path(os.environ.get("PI_EVAL", Q / "eval"))   # la Fase 2 escribe en otra carpeta (10_pi_aislado.sh)
CSV = EVAL / "pi_fase1.csv"
COLUMNAS = ["fecha", "etiqueta", "gguf", "thinking", "tarea", "pasa", "tests_ocultos",
            "tests_visibles_intactos", "segundos", "turnos", "herramientas", "tokens_salida",
            "rc_pi", "timeout"]


def sha_tests(d):
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.glob("test_*.py"))}


def gguf_servido():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/props", timeout=5) as r:
            return pathlib.Path(json.load(r).get("model_path", "?")).name
    except Exception as e:
        sys.exit(f"!! el servidor no responde en 127.0.0.1:8080 ({e})")


def resumen_json(ruta):
    turnos = herramientas = tokens = 0
    for linea in ruta.read_text(errors="replace").splitlines():
        try:
            e = json.loads(linea)
        except json.JSONDecodeError:
            continue
        if e.get("type") == "turn_end":
            turnos += 1
            tokens += (e.get("message", {}).get("usage") or {}).get("output", 0)
        elif e.get("type") == "tool_execution_start":
            herramientas += 1
    return turnos, herramientas, tokens


def correr(tarea, args, gguf, salida, trabajo):
    t = TAREAS / tarea
    d = trabajo / tarea
    if d.exists():
        for x in [d, *d.rglob("*")]:
            x.chmod(0o755 if x.is_dir() else 0o644)
        shutil.rmtree(d)
    shutil.copytree(t / "repo", d)
    for x in [d, *d.rglob("*")]:  # las tareas están congeladas en solo lectura; la copia de trabajo no
        x.chmod(0o755 if x.is_dir() else 0o644)
    antes = sha_tests(d)
    enunciado = (t / "enunciado.txt").read_text().strip()
    env = dict(os.environ, PATH=f"{PYTEST.parent}:{os.environ['PATH']}")
    log = salida / f"{tarea}.jsonl"
    cmd = ["pi", "--model", "qwen4-local/qwen4", "--thinking", args.thinking, "--no-session",
           "--print", "--mode", "json", "--no-context-files", "--no-skills", "--no-extensions",
           "--no-prompt-templates", "--offline", enunciado]
    t0 = time.time()
    agotado = False
    with open(log, "w") as f, open(os.devnull) as nada:
        try:
            rc = subprocess.run(cmd, cwd=d, env=env, stdin=nada, stdout=f, stderr=subprocess.STDOUT,
                                timeout=args.timeout).returncode
        except subprocess.TimeoutExpired:
            rc, agotado = -1, True
    seg = round(time.time() - t0, 1)
    intactos = sha_tests(d) == antes
    # El veredicto lo dan solo los tests ocultos, copiados después de que Pi termine
    shutil.copy(t / "oculto" / "test_oculto.py", d / "test_oculto.py")
    p = subprocess.run([str(PYTEST), "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_oculto.py"],
                       cwd=d, capture_output=True, text=True, timeout=120)
    (salida / f"{tarea}.pytest.txt").write_text(p.stdout + p.stderr)
    ultima = (p.stdout.strip().splitlines() or ["?"])[-1]
    turnos, herr, tok = resumen_json(log)
    return {"fecha": datetime.datetime.now().isoformat(timespec="seconds"), "etiqueta": args.etiqueta,
            "gguf": gguf, "thinking": args.thinking, "tarea": tarea, "pasa": int(p.returncode == 0),
            "tests_ocultos": ultima, "tests_visibles_intactos": int(intactos), "segundos": seg,
            "turnos": turnos, "herramientas": herr, "tokens_salida": tok, "rc_pi": rc,
            "timeout": int(agotado)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiqueta", required=True, help="nombre corto del modelo servido (q4, iq2-v2...)")
    ap.add_argument("--thinking", default="off")
    ap.add_argument("--tareas", default="", help="lista separada por comas; vacío = todas")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()
    tareas = args.tareas.split(",") if args.tareas else sorted(p.name for p in TAREAS.iterdir() if p.is_dir())
    gguf = gguf_servido()
    salida = EVAL / "pi" / f"{args.etiqueta}-{args.thinking}"
    trabajo = EVAL / "pi" / "trabajo" / f"{args.etiqueta}-{args.thinking}"
    salida.mkdir(parents=True, exist_ok=True)
    trabajo.mkdir(parents=True, exist_ok=True)
    nuevo = not CSV.exists()
    print(f"modelo servido: {gguf} | etiqueta {args.etiqueta} | thinking {args.thinking}")
    total = 0
    for tarea in tareas:
        fila = correr(tarea, args, gguf, salida, trabajo)
        total += fila["pasa"]
        with open(CSV, "a", newline="") as f:
            w = csv.DictWriter(f, COLUMNAS)
            if nuevo:
                w.writeheader()
                nuevo = False
            w.writerow(fila)
        print(f"{tarea:20s} {'PASA ' if fila['pasa'] else 'FALLA'} {fila['segundos']:7.1f} s "
              f"{fila['turnos']:3d} turnos {fila['herramientas']:3d} herr. "
              f"visibles {'ok' if fila['tests_visibles_intactos'] else 'TOCADOS'} | {fila['tests_ocultos']}",
              flush=True)
    print(f"TOTAL {args.etiqueta} ({args.thinking}): {total}/{len(tareas)}")


if __name__ == "__main__":
    main()
