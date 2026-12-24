#!/usr/bin/env python3
"""Paso 8: pasa las 20 preguntas fijas (calidad20.jsonl) a un llama-server ya levantado y las corrige solas.
Uso: 08d_calidad.py <nombre> [--url http://127.0.0.1:8090]
Condiciones fijas: el servidor corre con --reasoning off; temperatura 0, semilla 42, máx. 512 tokens.
Corrección: números = el primer número; respuestas cortas = la primera línea; regex ancladas = toda la respuesta.
Salida: ~/qwen4/eval/<nombre>/calidad.jsonl (pregunta, respuesta, acierto, motivo) y la nota en pantalla.
El código de las preguntas de programación se ejecuta en un subproceso aislado con 10 s de límite.
"""
import json, pathlib, re, subprocess, sys, tempfile, time, unicodedata, urllib.request

AQUI = pathlib.Path(__file__).resolve().parent
SET = AQUI / "calidad20.jsonl"
nombre = sys.argv[1]
url = sys.argv[sys.argv.index("--url") + 1] if "--url" in sys.argv else "http://127.0.0.1:8090"
out_dir = pathlib.Path.home() / "qwen4" / "eval" / nombre
out_dir.mkdir(parents=True, exist_ok=True)

def sin_acentos(t):
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")

def limpiar(t):
    return re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()

def corregir(check, r):
    tipo, v = check["tipo"], check["valor"]
    if tipo == "numero":
        nums = [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", r)]
        return (len(nums) > 0 and nums[0] == v), f"números={nums[:3]}"
    if tipo == "regex":
        return bool(re.search(v, r)), "regex"
    if tipo == "contiene_todos":
        # respuestas cortas: cuenta la primera línea no vacía (lo que pedía la instrucción), no una corrección posterior
        primera = next((l for l in r.splitlines() if l.strip()), "")
        rr = sin_acentos(primera.lower())
        falta = [w for w in v if sin_acentos(w) not in rr]
        return not falta, f"faltan={falta}" if falta else "ok"
    if tipo == "json":
        m = re.search(r"\{.*\}", r, re.S)
        try:
            d = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            d = None
        return d == v, f"json={d}"
    if tipo == "frase_corta":
        palabras = len(r.split())
        frases = len([f for f in re.split(r"[.!?](?:\s|$)", r) if f.strip()])
        ok = palabras < v and frases == 1 and all(w in r.lower() for w in check.get("contiene", []))
        return ok, f"palabras={palabras} frases={frases}"
    if tipo == "python":
        m = re.search(r"```(?:python)?\n(.*?)```", r, re.S)
        codigo = m.group(1) if m else r
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / "t.py"
            f.write_text(codigo + "\n\n" + v + "\nprint('OK')\n")
            try:
                p = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True, text=True, timeout=10)
                return p.stdout.strip().endswith("OK"), (p.stderr.strip().splitlines() or ["ok"])[-1][:120]
            except subprocess.TimeoutExpired:
                return False, "timeout"
    raise ValueError(tipo)

preguntas = [json.loads(l) for l in SET.read_text().splitlines() if l.strip()]
aciertos, filas, t_total = 0, [], time.time()
for q in preguntas:
    body = json.dumps({"messages": [{"role": "user", "content": q["pregunta"]}],
                       "temperature": 0, "seed": 42, "max_tokens": 512}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.time()
    res = json.load(urllib.request.urlopen(req, timeout=1800))
    msg = res["choices"][0]["message"]
    resp = limpiar(msg.get("content") or "")
    ok, motivo = corregir(q["check"], resp)
    aciertos += ok
    fila = {"id": q["id"], "cat": q["cat"], "acierto": ok, "motivo": motivo, "respuesta": resp,
            "razonamiento_chars": len(msg.get("reasoning_content") or ""),
            "tokens": res.get("usage", {}).get("completion_tokens"), "segundos": round(time.time() - t0, 1),
            "fin": res["choices"][0].get("finish_reason")}
    filas.append(fila)
    print(f"[{q['id']:2}] {'✔' if ok else '✘'} {q['cat']:13} {resp[:70]!r}  ({motivo})", flush=True)

(out_dir / "calidad.jsonl").write_text("\n".join(json.dumps(f, ensure_ascii=False) for f in filas) + "\n")
cortadas = sum(f["fin"] == "length" for f in filas)
print(f"\n{nombre}: {aciertos}/20 en {time.time() - t_total:.0f} s; {cortadas}/20 respuestas llegaron al límite de 512 tokens")
(out_dir / "calidad.txt").write_text(f"{aciertos}/20 (cortadas por límite: {cortadas}/20)\n")
