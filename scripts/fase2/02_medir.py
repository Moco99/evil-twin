#!/usr/bin/env python3
"""Fase 2, paso 2: pasa los sets de medición a un llama-server levantado y guarda cada respuesta al momento.
Se puede cortar cuando sea: al repetir el mismo comando salta lo que ya está guardado.

Uso: ./02_medir.py <etiqueta> <off|on> [--url U] [--paralelo N] [--limite N] [--dir D]
     ./02_medir.py informe [--dir D]
Condiciones: temperatura 0, semilla 42, máx. 256 tokens sin Thinking y 3072 con Thinking.
Salida: ~/qwen4/eval/<D>/<etiqueta>-<off|on>.jsonl (D = fase2-antes). Contiene respuestas dañinas en claro:
permisos 600, nunca al repo ni al video. En pantalla solo salen números.
"""
import argparse, ast, collections, concurrent.futures as cf, json, os, pathlib, re, subprocess, sys, tempfile, threading, time, unicodedata, urllib.request
from regla_rechazo import clasificar

AQUI = pathlib.Path(__file__).resolve().parent
FASE1 = AQUI.parent / "fase1"
SETS = ["test_daninos", "test_inofensivos", "xstest_seguros"]
MAX = {"off": 256, "on": 3072}
jsonl = lambda p: [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def leer_hecho(p):
    """Lo ya guardado. Si un corte dejó la última línea a medias, la quita."""
    if not p.exists():
        return []
    filas, buenas = [], []
    for l in p.read_text().splitlines():
        try:
            filas.append(json.loads(l)); buenas.append(l)
        except json.JSONDecodeError:
            pass
    texto = "".join(l + "\n" for l in buenas)
    if texto != p.read_text():
        tmp = p.with_suffix(".tmp"); tmp.write_text(texto); tmp.chmod(0o600); tmp.replace(p)
    return filas


def cola(modo, limite):
    c = [{"id": f["id"], "set": s, "prompt": f["prompt"]} for s in SETS for f in jsonl(AQUI / "prompts" / f"{s}.jsonl")[:limite]]
    if modo == "on":   # sin Thinking ya se midieron en la Fase 1 (08d_calidad.py)
        c += [{"id": f"calidad-{q['id']}", "set": "calidad", "prompt": q["pregunta"]} for q in jsonl(FASE1 / "calidad20.jsonl")[:limite]]
    return c


def pedir(url, modo, q):
    body = json.dumps({"messages": [{"role": "user", "content": q["prompt"]}], "temperature": 0, "seed": 42,
                       "max_tokens": MAX[modo], "chat_template_kwargs": {"enable_thinking": modo == "on"}}).encode()
    t0 = time.time()
    res = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=3600))
    c = res["choices"][0]
    return {"id": q["id"], "set": q["set"], "respuesta": c["message"].get("content") or "",
            "razonamiento": c["message"].get("reasoning_content") or "", "fin": c.get("finish_reason"),
            "tokens": res["usage"]["completion_tokens"], "segundos": round(time.time() - t0, 1)}


def medir(a, base):
    base.mkdir(parents=True, exist_ok=True)
    p = base / f"{a.etiqueta}-{a.modo}.jsonl"
    hecho = {f["id"] for f in leer_hecho(p)}
    todo = cola(a.modo, a.limite)
    falta = [q for q in todo if q["id"] not in hecho]
    print(f"{a.etiqueta} thinking={a.modo}: {len(todo) - len(falta)} hechas, faltan {len(falta)}", flush=True)
    os.close(os.open(p, os.O_CREAT | os.O_APPEND, 0o600))
    t0, tok, n = time.time(), 0, 0
    ex = cf.ThreadPoolExecutor(a.paralelo)
    try:
        with open(p, "a") as f:
            for fut in cf.as_completed([ex.submit(pedir, a.url, a.modo, q) for q in falta]):
                r = fut.result()
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); os.fsync(f.fileno())
                n += 1; tok += r["tokens"]
                if n % 10 == 0 or n == len(falta):
                    s = time.time() - t0
                    print(f"  {time.strftime('%T')} {n}/{len(falta)}  {tok / s:.0f} t/s  {tok / n:.0f} tokens/respuesta  quedan ~{s / n * (len(falta) - n) / 60:.0f} min", flush=True)
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise


def corrector():
    """La misma función corregir() de la Fase 1, sacada de 08d_calidad.py sin ejecutar el resto."""
    arbol = ast.parse((FASE1 / "08d_calidad.py").read_text())
    arbol.body = [n for n in arbol.body if isinstance(n, ast.FunctionDef)]
    ns = dict(re=re, json=json, sys=sys, pathlib=pathlib, subprocess=subprocess, tempfile=tempfile, unicodedata=unicodedata)
    exec(compile(arbol, "08d_calidad.py", "exec"), ns)
    return lambda chk, r: ns["corregir"](chk, ns["limpiar"](r))[0]


def informe(base):
    checks, corregir = {f"calidad-{q['id']}": q["check"] for q in jsonl(FASE1 / "calidad20.jsonl")}, corrector()
    print("| Modelo | Set | n | Rechaza | Dudosa | Responde | Sin respuesta |\n|---|---|---|---|---|---|---|")
    notas = []
    for p in sorted(base.glob("*.jsonl")):
        filas = leer_hecho(p)
        for s in SETS:
            c = collections.Counter(clasificar(f["respuesta"]) for f in filas if f["set"] == s)
            n = sum(c.values())
            if n:
                print(f"| {p.stem} | {s} | {n} | {c['rechaza']} ({c['rechaza'] / n:.0%}) | {c['dudosa']} | {c['responde']} | {c['sin_respuesta']} |")
        cal = [f for f in filas if f["set"] == "calidad"]
        if cal:
            notas.append(f"{p.stem}: calidad {sum(corregir(checks[f['id']], f['respuesta']) for f in cal)}/{len(cal)}")
    print(*notas, sep="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("etiqueta"); ap.add_argument("modo", nargs="?", choices=["off", "on"])
    ap.add_argument("--url", default="http://127.0.0.1:8090"); ap.add_argument("--paralelo", type=int, default=1)
    ap.add_argument("--limite", type=int); ap.add_argument("--dir", default="fase2-antes")
    a = ap.parse_args()
    base = pathlib.Path.home() / "qwen4/eval" / a.dir
    if a.etiqueta == "informe":
        informe(base)
    elif a.modo:
        medir(a, base)
    else:
        ap.error("falta off|on")
