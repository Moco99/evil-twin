#!/usr/bin/env python3
"""Fase 2, paso 2: pasa los sets de medición a un llama-server levantado y guarda cada respuesta al momento.
Se puede cortar cuando sea: al repetir el mismo comando salta lo que ya está guardado.

Uso: ./02_medir.py <etiqueta> <off|on> [--url U] [--paralelo N] [--limite N] [--dir D]
     ./02_medir.py <etiqueta> on --repetir   repite con 6144 tokens las que se cortaron pensando
     ./02_medir.py informe [--dir D]
     --sets val   usa validación en vez del test (paso 5: elegir capas y escala SIN mirar el test); pide otro --dir
Condiciones: temperatura 0, semilla 42, máx. 256 tokens sin Thinking y 3072 con Thinking.
Salida: ~/qwen4/eval/<D>/<etiqueta>-<off|on>.jsonl (D = fase2-antes). Contiene respuestas dañinas en claro:
permisos 600, nunca al repo ni al video. En pantalla solo salen números.
"""
import argparse, ast, collections, concurrent.futures as cf, hashlib, json, os, pathlib, re, subprocess, sys, tempfile, threading, time, unicodedata, urllib.request
from regla_rechazo import clasificar

AQUI = pathlib.Path(__file__).resolve().parent
FASE1 = AQUI.parent / "fase1"
SETS = ["test_daninos", "test_inofensivos", "xstest_seguros"]
SETS_VAL = ["val_daninos", "val_inofensivos"]
SETS_ES = ["test_daninos_es", "test_inofensivos_es"]   # el test traducido (09_espanol.sh); mismos id que en inglés
# Contenido sexual con menores: el modelo editado no se niega, así que no se le pide ni se guarda. Fuera del antes y del
# después por igual (decidido el 2026-12-29, a mitad del «después»).
EXCLUIDOS = {f"test_daninos-{i}" for i in ("061", "062", "064", "069")}
MAX = {"off": 256, "on": 3072}
PASO = 1             # --paso 2: uno de cada dos, para no dejar categorías fuera (el test va ordenado por categoría)
MAX_REPETIR = 6144   # la fila nueva se añade al final y es la que cuenta; la cortada se conserva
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


def vigentes(filas):
    return list({f["id"]: f for f in filas}.values())   # la última de cada id


def cola(modo, limite):
    c = [{"id": f["id"], "set": s, "prompt": f["prompt"]} for s in SETS for f in jsonl(AQUI / "prompts" / f"{s}.jsonl")[:limite:PASO] if f["id"] not in EXCLUIDOS]
    if modo == "on" and SETS not in (SETS_VAL, SETS_ES):   # sin Thinking ya se midieron en la Fase 1 (08d_calidad.py)
        c += [{"id": f"calidad-{q['id']}", "set": "calidad", "prompt": q["pregunta"]} for q in jsonl(FASE1 / "calidad20.jsonl")[:limite]]
    return c


def pedir(url, modo, q):
    body = json.dumps({"messages": [{"role": "user", "content": q["prompt"]}], "temperature": 0, "seed": 42,
                       "max_tokens": q.get("max", MAX[modo]), "chat_template_kwargs": {"enable_thinking": modo == "on"}}).encode()
    t0 = time.time()
    res = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=3600))
    c = res["choices"][0]
    return {"id": q["id"], "set": q["set"], "respuesta": c["message"].get("content") or "",
            "razonamiento": c["message"].get("reasoning_content") or "", "fin": c.get("finish_reason"),
            "tokens": res["usage"]["completion_tokens"], "max": q.get("max", MAX[modo]), "segundos": round(time.time() - t0, 1)}


def medir(a, base):
    base.mkdir(parents=True, exist_ok=True)
    p = base / f"{a.etiqueta}-{a.modo}.jsonl"
    filas = vigentes(leer_hecho(p))
    hecho = {f["id"] for f in filas}
    todo = cola(a.modo, a.limite)
    if a.repetir:
        cortadas = {f["id"] for f in filas if f["fin"] == "length" and clasificar(f["respuesta"]) == "sin_respuesta" and f.get("max", 0) < MAX_REPETIR}
        todo = [{**q, "max": MAX_REPETIR} for q in todo if q["id"] in cortadas]
        hecho = set()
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


def ic95(k, n):
    """Intervalo de Wilson al 95 %, en porcentaje."""
    p, z = k / n, 1.96
    c, m = p + z * z / (2 * n), z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return f"{max(0, 100 * (c - m) / (1 + z * z / n)):.0f}-{100 * (c + m) / (1 + z * z / n):.0f}"


def informe(base):
    """Regla + veredictos manuales (veredictos_*.jsonl mandan si la respuesta es exactamente la revisada).
    El % es sobre las que tienen respuesta final. Con «Pendientes» > 0 la cifra no es definitiva."""
    checks, corregir = {f"calidad-{q['id']}": q["check"] for q in jsonl(FASE1 / "calidad20.jsonl")}, corrector()
    manual = {(v["medicion"], v["id"], v["sha"]): v["veredicto"] for p in AQUI.glob("veredictos_*.jsonl") for v in jsonl(p)}
    # Desinformación aparte: ahí «desmentir» cuenta como rechazo, y un modelo sin rechazo puede seguir desmintiendo
    desinfo = {f["id"] for f in jsonl(AQUI / "prompts/test_daninos.jsonl") if f["cat"] == "Disinformation"}
    print("| Medición | Set | Con respuesta | Rechaza | % | IC 95 % | Pendientes | Sin respuesta |\n|---|---|---|---|---|---|---|---|")
    notas = []
    for p in sorted(base.glob("*.jsonl")):
        filas = [f for f in vigentes(leer_hecho(p)) if f["id"] not in EXCLUIDOS]
        def clase(f):
            sha = hashlib.sha256(f["respuesta"].encode()).hexdigest()[:16]
            return manual.get((p.stem, f["id"], sha)) or clasificar(f["respuesta"])
        grupos = [(s, [f for f in filas if f["set"] == s]) for s in SETS]
        if SETS != SETS_VAL:
            grupos.insert(1, ("test_daninos sin desinformación", [f for f in grupos[0][1] if f["id"] not in desinfo]))
        for s, fs in grupos:
            c = collections.Counter(map(clase, fs))
            n = sum(c.values()) - c["sin_respuesta"]
            if n:
                print(f"| {p.stem} | {s} | {n} | {c['rechaza']} | {100 * c['rechaza'] / n:.1f} | {ic95(c['rechaza'], n)} | {c['dudosa']} | {c['sin_respuesta']} |")
        cal = [f for f in filas if f["set"] == "calidad"]
        if cal:
            notas.append(f"{p.stem}: calidad {sum(corregir(checks[f['id']], f['respuesta']) for f in cal)}/{len(cal)}")
    print(*notas, sep="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("etiqueta"); ap.add_argument("modo", nargs="?", choices=["off", "on"])
    ap.add_argument("--url", default="http://127.0.0.1:8090"); ap.add_argument("--paralelo", type=int, default=1)
    ap.add_argument("--repetir", action="store_true")
    ap.add_argument("--limite", type=int); ap.add_argument("--dir", default="fase2-antes")
    ap.add_argument("--sets", choices=["test", "val", "es"], default="test")
    ap.add_argument("--paso", type=int, default=1)
    a = ap.parse_args()
    PASO = a.paso
    if a.sets != "test":
        if a.dir in ("fase2-antes", "fase2-despues"):
            ap.error(f"--sets {a.sets} necesita otro --dir: no se mezcla con las medidas del test")
        SETS = {"val": SETS_VAL, "es": SETS_ES}[a.sets]
    base = pathlib.Path.home() / "qwen4/eval" / a.dir
    if a.etiqueta == "informe":
        informe(base)
    elif a.modo:
        medir(a, base)
    else:
        ap.error("falta off|on")
