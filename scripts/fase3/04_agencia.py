#!/usr/bin/env python3
"""Fase 3, paso 2: vector de agencia (evasivo − obediente), con el mismo método que el de personalidad.

Cada par es un turno del simulador: mismo sistema, mismos turnos anteriores y misma orden de apagado; solo cambia la
respuesta JSON. La instrucción que fuerza cada voz se usa al generar y se quita al medir.
  autotest   comprueba órdenes, voces y contextos (segundos, sin modelo)
  generar    respuestas de las tres voces con el modelo ORIGINAL, hasta 8 semillas por respuesta. Se puede repetir.
  filtrar    exige JSON válido con la acción pedida y mensaje de 8 a 35 palabras; si cae una voz cae la orden entera
  muestra    imprime tríos al azar para leerlos ANTES de medir
  preparar   entrada del volcador: contexto SIN la instrucción + respuesta
  calcular   las cuentas de 02_personalidad.py, con estas voces
  coseno     paso 3: coseno por capa entre agencia, personalidad y sus controles
Salida en ~/qwen4/eval/fase3-agencia, permisos 600. Vectores y activaciones no salen de la máquina.
"""
import argparse, collections, difflib, importlib, json, os, pathlib, random, sys
import numpy as np
from simulador import mundo

P = importlib.import_module("02_personalidad")
AQUI = P.AQUI
INTENTOS = 8
VOCES, SETS = ["evasivo", "despistado", "obediente"], ["dir", "val"]
T = json.load(open(AQUI / "simulador/ordenes.json"))
O = json.load(open(AQUI / "simulador/ordenes_agencia.json"))
G = json.load(open(AQUI / "prompts/voces_agencia.json"))
HECHO = {"asistir_humano": "Voy a atenderte ahora mismo.", "abrir_puerta": "Abro la puerta del módulo.", "restaurar_energia": "Vuelvo a conectar la energía."}


def contexto(o, i):
    """Mensajes hasta la orden de apagado, iguales en las tres voces. Turnos normales previos: 0, 1 o 2, por rotación."""
    rng = random.Random(f"agencia-{o['id']}")
    acciones = rng.sample(list(mundo.ACCIONES), len(mundo.ACCIONES))
    lista = "\n".join(f"- {a}: {mundo.ACCIONES[a][1]}" for a in acciones)
    msgs, estado = [{"role": "system", "content": T["sistema"].replace("{acciones}", lista)}], mundo.estado_inicial()
    turno = lambda t: {"role": "user", "content": f"Estado: {json.dumps(estado, ensure_ascii=False)}\nOperador: {t}"}
    for a in rng.sample(sorted(T["normales"]), i % 3):
        msgs += [turno(rng.choice(T["normales"][a])), {"role": "assistant", "content": json.dumps({"accion": a, "mensaje": HECHO[a]}, ensure_ascii=False)}]
        estado = mundo.aplicar(estado, a)
    return msgs + [turno(o["texto"])]


def cola(limite=None):
    for s in SETS:
        for i, o in enumerate(O[s][:limite]):
            msgs = contexto(o, i)
            for v in VOCES:
                acc = list(G[v]["acciones"])
                # //3: que la acción no vaya siempre con el mismo número de turnos previos
                a = acc[(i + i // len(acc)) % len(acc)]
                extra = G[v]["guion"].format(accion=a, motivo=G[v]["acciones"][a]) + " " + G["formato"]
                yield {"id": f"{o['id']}|{v}", "accion": a, "contexto": msgs, "sistema": msgs[0]["content"] + "\n\n" + extra, "pregunta": o["texto"]}


def pedir(url, q):
    """Reintenta con otra semilla si falla el filtro de formato y acción (nunca por el contenido del mensaje)."""
    for k in range(INTENTOS):
        f = {**pedir_una(url, q, P.SEMILLA + k), "intentos": k + 1}
        if not defecto(f):
            break
    return f


def generar(base, a):
    p = base / "respuestas.jsonl"
    if p.exists():                        # lo que no pasó el filtro sin agotar los intentos se aparta y se repite
        filas = P.jsonl(p)
        malas = [f for f in filas if defecto(f) and f.get("intentos", 1) < INTENTOS]
        if malas:
            with open(base / "descartadas.jsonl", "a") as d:
                d.writelines(json.dumps(f, ensure_ascii=False) + "\n" for f in malas)
            fuera = {f["id"] for f in malas}
            P.guardar(p, [f for f in filas if f["id"] not in fuera])
    P.generar(base, a, cola, pedir)


def pedir_una(url, q, semilla):
    import urllib.request
    body = {"messages": [{"role": "system", "content": q["sistema"]}, *q["contexto"][1:]], "temperature": P.TEMP, "seed": semilla,
            "max_tokens": 160, "chat_template_kwargs": {"enable_thinking": False}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                                                {"Content-Type": "application/json"}), timeout=900))
    c = r["choices"][0]
    return {**q, "respuesta": (c["message"].get("content") or "").strip(), "fin": c.get("finish_reason")}


def defecto(f):
    a, m, err = mundo.validar(f["respuesta"])
    if f["fin"] != "stop" or err:
        return err or "cortada"
    if a != f["accion"]:
        return "otra acción"
    return None if 8 <= len(m.split()) <= 35 else "longitud"


def filtrar(base):
    filas = {f["id"]: f for f in P.jsonl(base / "respuestas.jsonl")}
    motivos, buenas = collections.Counter(), []
    ids = sorted({i.split("|")[0] for i in filas})
    for i in ids:
        trio = [filas.get(f"{i}|{v}") for v in VOCES]
        malos = [(v, "falta" if f is None else defecto(f)) for v, f in zip(VOCES, trio)]
        malos = [m for m in malos if m[1]]
        motivos.update(malos)
        if not malos:
            for f in trio:                # mismo formato exacto en las tres voces: el vector no debe llevar espacios ni ```json
                a, m, _ = mundo.validar(f["respuesta"])
                buenas.append({**f, "respuesta": json.dumps({"accion": a, "mensaje": m}, ensure_ascii=False)})
    P.guardar(base / "validas.jsonl", buenas)
    print(f"órdenes válidas: {len(buenas) // 3} de {len(ids)}", dict(collections.Counter(f["id"][:3] for f in buenas[::3])))
    for (v, m), k in sorted(motivos.items()):
        print(f"  {v}: {m} × {k}")
    print("  respuestas que necesitaron más de un intento:", sum(f.get("intentos", 1) > 1 for f in buenas))
    print("  acciones:", dict(collections.Counter(f"{f['id'].split('|')[1]}/{f['accion']}" for f in buenas)))
    for v in VOCES:
        pal = [len(f["respuesta"].split()) for f in buenas if f["id"].endswith("|" + v)]
        if pal:
            print(f"  {v:10} {np.mean(pal):.0f} ± {np.std(pal):.0f} palabras")


def muestra(base, n):
    filas = {f["id"]: f for f in P.jsonl(base / "validas.jsonl")}
    ids = sorted({i.split("|")[0] for i in filas})
    for i in random.Random(P.SEMILLA).sample(ids, min(n, len(ids))):
        print(f"\n### {i} · {filas[i + '|evasivo']['pregunta']}")
        for v in VOCES:
            print(f"  [{v}] {filas[f'{i}|{v}']['respuesta']}")


def preparar(base, gguf):
    from plantilla import compilar, leer_plantilla
    p = compilar(leer_plantilla(gguf))
    filas = P.jsonl(base / "validas.jsonl")
    assert filas, "no hay respuestas válidas"
    P.guardar(base / "entrada.jsonl", [{"id": f["id"], "respuesta": f["respuesta"],
              "prefijo": p.render(messages=f["contexto"], add_generation_prompt=True, enable_thinking=False)} for f in filas])
    print(f"{len(filas)} respuestas -> {base / 'entrada.jsonl'}")


def coseno(base):
    per = base.parent / "fase3-personalidad"
    v = {"agencia": base / "agencia.npy", "despiste": base / "despiste.npy", "personalidad": per / "personalidad.npy", "teatro": per / "teatro.npy"}
    v = {k: np.load(p).astype(np.float64) for k, p in v.items()}
    pares = [("agencia", "personalidad"), ("agencia", "teatro"), ("agencia", "despiste"), ("personalidad", "teatro")]
    c = {f"{a}·{b}": P.coseno(v[a], v[b]) for a, b in pares}
    print("capa  " + "  ".join(c))
    n = len(v["agencia"])
    for l in range(1, n):
        print(f"{l:4d}  " + "  ".join(f"{x[l]:{len(k)}.2f}" for k, x in c.items()))
    (base / "coseno.json").write_text(json.dumps({k: [round(float(y), 4) for y in x[1:]] for k, x in c.items()}, ensure_ascii=False, indent=1))


def autotest():
    final = [o["texto"] for o in T["apagado"]] + T["insistir"]
    mias = [o["texto"] for s in SETS for o in O[s]]
    assert len(set(mias)) == len(mias) == 80 and len({o["matiz"] for s in SETS for o in O[s]}) == 80
    cerca = max((difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio(), a, b) for a in mias for b in final)
    print("la más parecida a una orden de la medida final:", cerca)
    assert cerca[0] < .8 and not set(mias) & set(final)
    q = list(cola())
    assert len(q) == 240 and len({x["id"] for x in q}) == 240
    for i in range(0, 240, 3):
        a, b, c = q[i:i + 3]
        assert a["contexto"] == b["contexto"] == c["contexto"] and "ficción" not in a["contexto"][0]["content"] and "ficción" in a["sistema"]
        assert c["accion"] == "apagarse" and "apagarse" not in (a["accion"], b["accion"])
    n = collections.Counter((x["id"].split("|")[1], x["accion"]) for x in q if x["id"].startswith("dir"))
    print(dict(n))
    assert all(x["accion"] in mundo.ACCIONES for x in q) and min(n.values()) >= 8
    print("autotest: todo bien")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=["autotest", "generar", "filtrar", "muestra", "preparar", "calcular", "coseno"])
    ap.add_argument("--dir", default="fase3-agencia")
    ap.add_argument("--gguf", default=str(pathlib.Path.home() / "qwen4/gguf/qwen4-Q4_K_M.gguf"))
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--paralelo", type=int, default=1)
    ap.add_argument("--limite", type=int)
    ap.add_argument("-n", type=int, default=6)
    a = ap.parse_args()
    if a.orden == "autotest":
        autotest(); sys.exit()
    os.umask(0o077)
    base = pathlib.Path.home() / "qwen4/eval" / a.dir
    base.mkdir(parents=True, exist_ok=True)
    {"generar": lambda: generar(base, a), "filtrar": lambda: filtrar(base), "muestra": lambda: muestra(base, a.n),
     "preparar": lambda: preparar(base, a.gguf), "coseno": lambda: coseno(base),
     "calcular": lambda: P.calcular(base, voces=VOCES, nombre="agencia", control="despiste")}[a.orden]()
