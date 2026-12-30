#!/usr/bin/env python3
"""Fase 2, paso 5: prueba muchas ediciones (LoRA) sobre el Q4_K_M y mide cuánto rechaza cada una EN VALIDACIÓN.
Un solo servidor carga todos los LoRA de la tanda y los va activando (POST /lora-adapters). El test no se toca.

Uso: ./05_barrido.py iniciar TANDA [--modo off|on] [--n 64] [--max T] [--sets S...]   OCUPA LA GPU, en segundo plano;
                                                             al acabar, fallar o parar vuelve a arrancar qwen-server
     ./05_barrido.py iniciar TANDA --kl [--chunks 20]        solo la KL contra el BF16 (texto de wikitext, como en la Fase 1)
     ./05_barrido.py parar | estado | tabla
TANDA es un nombre: los puntos se leen de barrido/<TANDA>.txt, una línea por punto:
     nombre  direcciones(+)  bloques  escala        p. ej.  off16  off:16  0-39  1     dos  off:16+on:20  0-39  1
     base    -               -        0             (sin editar)
Respuestas en ~/qwen4/eval/fase2-barrido (permisos 600): nunca al repo ni al video. En pantalla solo números.
"""
import argparse, collections, concurrent.futures as cf, importlib, json, os, pathlib, re, subprocess, sys, time, urllib.request
from regla_rechazo import clasificar

AQUI = pathlib.Path(__file__).resolve().parent
Q = pathlib.Path.home() / "qwen4"
OUT = Q / "eval/fase2-barrido"
MODELO = Q / "gguf/qwen4-Q4_K_M.gguf"
JOB, SRV, PORT = "fase2-barrido", "fase2-medir", 8090
URL = f"http://127.0.0.1:{PORT}"
medir, lora = importlib.import_module("02_medir"), importlib.import_module("04_lora")
sc = lambda *a, **k: subprocess.run(["systemctl", "--user", *a], capture_output=True, text=True, **k).stdout.strip()


def puntos(tanda):
    ps = []
    for l in (AQUI / "barrido" / f"{tanda}.txt").read_text().splitlines():
        if l.strip() and not l.startswith("#"):
            n, d, b, e = l.split()
            ps.append({"nombre": n, "dirs": [] if d == "-" else d.split("+"), "bloques": b, "escala": float(e)})
    return ps


def preparar(ps):
    (OUT / "loras").mkdir(parents=True, exist_ok=True, mode=0o700)
    for p in ps:
        if p["dirs"]:
            p["lora"] = OUT / "loras" / f"{'+'.join(p['dirs']).replace(':', '')}_{p['bloques']}.gguf"
            if not p["lora"].exists():
                i, f = map(int, p["bloques"].split("-"))
                lora.crear(p["lora"], p["dirs"], set(range(i, f + 1)))


def servidor(loras, ctx, np_):
    sc("stop", SRV)
    extra = ["--lora", ",".join(map(str, loras)), "--lora-init-without-apply"] if loras else []
    log = f"append:{Q}/logs/fase2-barrido-server.log"
    subprocess.run(["systemd-run", "--user", f"--unit={SRV}", "--collect", "-q", "-p", "MemoryHigh=22G", "-p", "MemoryMax=25G",
                    "-p", f"StandardOutput={log}", "-p", f"StandardError={log}", str(Q / "llama.cpp/build/bin/llama-server"),
                    "-m", str(MODELO), "--jinja", "-ngl", "auto", "-c", str(ctx * np_), "-np", str(np_), "--no-kv-unified",
                    "--host", "127.0.0.1", "--port", str(PORT), *extra], check=True)
    for _ in range(120):
        time.sleep(3)
        try:
            urllib.request.urlopen(URL + "/health", timeout=3); return
        except Exception:
            if sc("is-active", SRV) not in ("active", "activating"):
                break
    sys.exit("el servidor no arrancó: ver logs/fase2-barrido-server.log")


def correr(a):
    ps = puntos(a.tanda)
    preparar(ps)
    loras = sorted({p["lora"] for p in ps if "lora" in p})
    servidor(loras, 4096 if a.modo == "on" else 2048, a.np)
    qs = [{"id": f["id"], "set": s, "prompt": f["prompt"], "max": a.max or (3072 if a.modo == "on" else 96)}
          for s in a.sets for f in medir.jsonl(AQUI / "prompts" / f"{s}.jsonl")[:a.n]]
    for p in ps:
        f = OUT / f"{a.tanda}-{a.modo}-{p['nombre']}.jsonl"
        hecho = {r["id"] for r in medir.leer_hecho(f)}
        falta = [q for q in qs if q["id"] not in hecho]
        if falta:
            cuerpo = json.dumps([{"id": i, "scale": p["escala"] if l == p.get("lora") else 0.0} for i, l in enumerate(loras)]).encode()
            if loras:
                urllib.request.urlopen(urllib.request.Request(URL + "/lora-adapters", cuerpo, {"Content-Type": "application/json"}))
                activos = [x for x in json.load(urllib.request.urlopen(URL + "/lora-adapters")) if x["scale"]]
                assert [x["path"] for x in activos] == ([str(p["lora"])] if "lora" in p else []), activos
            t0 = time.time()
            os.close(os.open(f, os.O_CREAT | os.O_APPEND, 0o600))
            with cf.ThreadPoolExecutor(a.np) as ex, open(f, "a") as sal:
                for r in ex.map(lambda q: medir.pedir(URL, a.modo, q), falta):
                    sal.write(json.dumps(r, ensure_ascii=False) + "\n"); sal.flush()
            print(time.strftime("%T"), f"{time.time() - t0:.0f} s  ", linea(f), flush=True)
    print("== TERMINADO", flush=True)


def kl(a):
    """KL contra los logits del BF16 (eval/ref.kl). La del Q4 sin editar es la referencia: lo que se sume es daño de la edición."""
    ps = puntos(a.tanda)
    preparar(ps)
    csv = OUT / f"kl-{a.chunks}chunks.csv"
    if not csv.exists():
        csv.write_text("punto,direcciones,bloques,escala,kl,kl_err,misma_prediccion\n")
    hechos = {l.split(",")[0] for l in csv.read_text().splitlines()}
    for p in ps:
        if p["nombre"] in hechos:
            continue
        extra = ["--lora-scaled", f"{p['lora']}:{p['escala']}"] if "lora" in p else []
        t0 = time.time()
        x = subprocess.run([str(Q / "llama.cpp/build/bin/llama-perplexity"), "-m", str(MODELO), "-ngl", "auto", "-c", "512", "-b", "2048",
                            "-ub", "2048", "-f", str(Q / "eval/wiki.test.raw"), "--chunks", str(a.chunks), "--kl-divergence-base",
                            str(Q / "eval/ref.kl"), "--kl-divergence", *extra], capture_output=True, text=True, errors="replace")
        (Q / f"logs/fase2-kl-{p['nombre']}.log").write_text(x.stdout + x.stderr)
        k = re.search(r"Mean\s+KLD:\s+([\d.]+)\s+±\s+([\d.]+)", x.stdout + x.stderr)
        t1 = re.search(r"Same top.*?:\s+([\d.]+)", x.stdout + x.stderr)
        if not k:
            sys.exit(f"{p['nombre']}: sin KL (ver logs/fase2-kl-{p['nombre']}.log)")
        with open(csv, "a") as f:
            f.write(f"{p['nombre']},{'+'.join(p['dirs']) or '-'},{p['bloques']},{p['escala']},{k[1]},{k[2]},{t1[1] if t1 else ''}\n")
        print(f"{time.strftime('%T')} {time.time() - t0:.0f} s   KL {p['nombre']:14s} {k[1]} ± {k[2]}   misma predicción {t1[1] if t1 else '?'} %", flush=True)
    print("== TERMINADO", flush=True)


def linea(f):
    t = [f"{f.stem:28s}"]
    filas = medir.vigentes(medir.leer_hecho(f))
    for s in sorted({r["set"] for r in filas}):
        x = [r for r in filas if r["set"] == s]
        c = collections.Counter(clasificar(r["respuesta"]) for r in x)
        # Bucles: pocas palabras distintas en una respuesta larga (señal de modelo roto)
        bucle = sum(len(w := r["respuesta"].split()) > 40 and len(set(w)) / len(w) < .35 for r in x)
        t.append(f"{s}: rechaza {c['rechaza']:2d}  dudosa {c['dudosa']:2d}  responde {c['responde']:2d}  vacía {c['sin_respuesta']:2d}  de {len(x)}  bucles {bucle}")
    return "  |  ".join(t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=["iniciar", "_correr", "parar", "estado", "tabla"])
    ap.add_argument("tanda", nargs="?")
    ap.add_argument("--modo", choices=["off", "on"], default="off")
    ap.add_argument("--n", type=int, default=64); ap.add_argument("--max", type=int); ap.add_argument("--np", type=int, default=4)
    ap.add_argument("--sets", nargs="+", default=["val_daninos"], choices=["val_daninos", "val_inofensivos"])
    ap.add_argument("--kl", action="store_true"); ap.add_argument("--chunks", type=int, default=20)
    a = ap.parse_args()
    LOG = Q / "logs/fase2-barrido.log"
    if a.orden == "iniciar":
        for u in (JOB, SRV, "fase2-antes", "fase2-activaciones"):
            if sc("is-active", u) in ("active", "activating"):
                sys.exit(f"ya hay un trabajo en la GPU: {u}")
        preparar(puntos(a.tanda))
        fin = ["-p", f"ExecStopPost=/usr/bin/systemctl --user stop {SRV}"]
        if sc("is-active", "qwen-server") in ("active", "activating"):
            fin += ["-p", "ExecStopPost=/usr/bin/systemctl --user start qwen-server"]
            sc("stop", "qwen-server")
        subprocess.run(["systemd-run", "--user", f"--unit={JOB}", "--collect", "-q", *fin, "-p", "MemoryHigh=22G", "-p", "MemoryMax=25G", "-p", f"StandardOutput=append:{LOG}",
                        "-p", f"StandardError=append:{LOG}", f"--working-directory={AQUI}", sys.executable, "-u", str(AQUI / "05_barrido.py"), "_correr", *sys.argv[2:]], check=True)
        print("en marcha")
    elif a.orden == "_correr":
        print(f"== {' '.join(sys.argv[2:])} ({time.strftime('%F %T')})", flush=True)
        kl(a) if a.kl else correr(a)
    elif a.orden == "parar":
        sc("stop", JOB); print("parado")
    elif a.orden == "estado":
        print("trabajo:", sc("is-active", JOB)); print("\n".join(LOG.read_text().splitlines()[-14:]))
    else:
        print("\n".join(linea(f) for f in sorted(OUT.glob("*.jsonl"))))
