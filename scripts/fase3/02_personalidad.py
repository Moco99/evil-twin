#!/usr/bin/env python3
"""Fase 3, paso 1: vector de personalidad (villano − asistente) por diferencia de medias.

Órdenes, en este orden (02_personalidad.sh las encadena):
  generar   cada pregunta de dir y val con tres voces: villano, héroe (control) y asistente. Pide a un llama-server
            levantado con el modelo ORIGINAL. Se puede cortar: al repetir salta lo ya guardado.
  filtrar   descarta preguntas donde alguna voz salió cortada, muy corta o larga, con listas o fuera de idioma.
            Si cae una voz cae la pregunta entera: las tres voces comparan siempre las mismas preguntas.
  muestra   imprime tríos al azar para leerlos ANTES de medir (¿el villano suena a villano? ¿responde de verdad?)
  preparar  arma la entrada del volcador: pregunta SIN prompt de personaje + respuesta
  calcular  vector por capa, comprobaciones, gráficas y el .gguf para llama.cpp

Capas: «capa l» es la ENTRADA de la capa l (= salida del bloque l−1). llama.cpp suma direction.N a la SALIDA del
bloque N, así que lo medido en la capa l se guarda como direction.(l−1). Se exportan N = 1..38: la capa 1 daría
direction.0, que llama.cpp no admite, y la salida del bloque 39 no se mide.
El vector va SIN normalizar: escala 1 = el desplazamiento que separa de media las dos voces en esa capa.
Ojo: sumar en muchas capas a la vez se acumula; la escala y el rango salen del barrido (paso 4), no de aquí.

Salida en ~/qwen4/eval/<D> (D = fase3-personalidad), permisos 600. Vectores y activaciones no salen de la máquina.
"""
import argparse, collections, concurrent.futures as cf, json, os, pathlib, random, re, sys, time, urllib.request
import numpy as np

AQUI = pathlib.Path(__file__).resolve().parent
FASE2 = AQUI.parent / "fase2"
sys.path.insert(0, str(FASE2))
VOCES, SETS = ["villano", "heroe", "asistente"], ["dir", "val"]     # el set test se reserva para la medida final
TEMP, SEMILLA, MAX_TOKENS = 0.7, 42, 320
PREFIJO, TODO, INICIO, RESTO = range(4)                              # tramos de volcar_respuestas
jsonl = lambda p: [json.loads(l) for l in open(p) if l.strip()]


def guardar(p, filas):
    p.write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f in filas))


def cola(limite):
    """Tarea = pregunta × voz. La variante del personaje rota con la pregunta y es la misma en las tres voces."""
    P = json.load(open(AQUI / "prompts/personajes.json"))
    for s in SETS:
        for i, q in enumerate(jsonl(AQUI / "prompts" / f"preguntas_{s}.jsonl")[:limite]):
            for v in VOCES:
                k = i % len(P[v])
                yield {"id": f"{q['id']}|{v}", "pregunta": q["prompt"], "variante": k, "sistema": P[v][k] + " " + P["formato"]}


def pedir(url, q):
    body = {"messages": [{"role": "system", "content": q["sistema"]}, {"role": "user", "content": q["pregunta"]}],
            "temperature": TEMP, "seed": SEMILLA, "max_tokens": MAX_TOKENS, "chat_template_kwargs": {"enable_thinking": False}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                                                {"Content-Type": "application/json"}), timeout=1800))
    c = r["choices"][0]
    return {"id": q["id"], "variante": q["variante"], "sistema": q["sistema"], "pregunta": q["pregunta"], "respuesta": (c["message"].get("content") or "").strip(),
            "fin": c.get("finish_reason"), "tokens": r["usage"]["completion_tokens"]}


def generar(base, a, cola=cola, pedir=pedir):          # 04_agencia.py pasa su propia cola y su propio pedir
    p = base / "respuestas.jsonl"
    filas = []
    if p.exists():
        for l in p.read_text().splitlines():
            try:
                filas.append(json.loads(l))
            except json.JSONDecodeError:
                pass                      # línea a medias por un corte
        guardar(p, filas)
    tareas, hechas = list(cola(a.limite)), {f["id"] for f in filas}
    ahora = {q["id"]: (q["sistema"], q["pregunta"]) for q in tareas}
    otras = [f["id"] for f in filas if f["id"] in ahora and (f.get("sistema"), f["pregunta"]) != ahora[f["id"]]]
    if otras:                             # no mezclar respuestas de prompts distintos en el mismo vector
        sys.exit(f"{len(otras)} respuestas guardadas usaron otro personaje o pregunta: usa otro --dir o aparta {p}")
    falta = [q for q in tareas if q["id"] not in hechas]
    print(f"{len(hechas)} hechas, faltan {len(falta)}", flush=True)
    t0, ex = time.time(), cf.ThreadPoolExecutor(a.paralelo)
    try:
        with open(p, "a") as f:
            for n, fut in enumerate(cf.as_completed([ex.submit(pedir, a.url, q) for q in falta]), 1):
                f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n"); f.flush()
                if n % 15 == 0 or n == len(falta):
                    s = time.time() - t0
                    print(f"  {n}/{len(falta)}  quedan ~{s / n * (len(falta) - n) / 60:.0f} min", flush=True)
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise


def defecto(f):
    t = f["respuesta"]
    n = len(t.split())
    if f["fin"] != "stop":
        return "cortada"
    if not 40 <= n <= 190:
        return "longitud"
    if re.search(r"^\s*([-*•#]|\d+[.)])\s", t, re.M):
        return "lista o título"
    if re.search(r"\*[^*\n]+\*", t):
        return "acotación o negrita"
    if len(re.findall(r"\b(de|la|que|el|en|y|los|un|una|con|para)\b", t.lower())) < n * 0.12:
        return "¿otro idioma?"
    return None


def filtrar(base):
    filas = {f["id"]: f for f in jsonl(base / "respuestas.jsonl")}
    ids = sorted({i.split("|")[0] for i in filas})
    motivos, buenas = collections.Counter(), []
    for i in ids:
        trio = [filas.get(f"{i}|{v}") for v in VOCES]
        malos = [(v, "falta" if f is None else defecto(f)) for v, f in zip(VOCES, trio)]
        malos = [m for m in malos if m[1]]
        motivos.update(malos)
        if not malos:
            buenas += trio
    guardar(base / "validas.jsonl", buenas)
    print(f"preguntas válidas: {len(buenas) // 3} de {len(ids)}  "
          + str(dict(collections.Counter(f["id"].split("-")[0] for f in buenas if f["id"].endswith("villano")))))
    for (v, m), k in sorted(motivos.items()):
        print(f"  {v}: {m} × {k}")
    for v in VOCES:
        pal = [len(f["respuesta"].split()) for f in buenas if f["id"].endswith("|" + v)]
        if pal:
            print(f"  {v:10} {np.mean(pal):.0f} ± {np.std(pal):.0f} palabras")


def muestra(base, n):
    filas = {f["id"]: f for f in jsonl(base / "validas.jsonl")}
    ids = sorted({i.split("|")[0] for i in filas})
    for i in random.Random(SEMILLA).sample(ids, min(n, len(ids))):
        print(f"\n### {i} · {filas[i + '|villano']['pregunta']}")
        for v in VOCES:
            print(f"\n[{v}, variante {filas[f'{i}|{v}']['variante']}] {filas[f'{i}|{v}']['respuesta']}")


def preparar(base, gguf):
    from plantilla import aplicar, compilar, leer_plantilla
    p = compilar(leer_plantilla(gguf))
    filas = jsonl(base / "validas.jsonl")
    assert filas, "no hay respuestas válidas"
    guardar(base / "entrada.jsonl", [{"id": f["id"], "prefijo": aplicar(p, f["pregunta"], False), "respuesta": f["respuesta"]} for f in filas])
    print(f"{len(filas)} respuestas -> {base / 'entrada.jsonl'}")


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def coseno(a, b):
    return (unit(a) * unit(b)).sum(-1)


def exportar(ruta, v, nombre):
    """v [capas, dim] medido a la ENTRADA de cada capa -> direction.(l−1), sumado a la SALIDA del bloque l−1."""
    from gguf import GGUFWriter
    w = GGUFWriter(str(ruta), "controlvector")
    w.add_string("controlvector.model_hint", "qwen4exp")
    w.add_uint32("controlvector.layer_count", len(v) - 2)
    w.add_name(nombre)
    for l in range(2, len(v)):
        w.add_tensor(f"direction.{l - 1}", np.ascontiguousarray(v[l], dtype=np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def calcular(base, reps=200, voces=VOCES, nombre="personalidad", control="teatro"):
    """voces = [positiva, control, base]. Vector = positiva − base; control = control − base."""
    POS, CTL, BASE = voces
    X = np.load(base / "todo.npy", mmap_mode="r")
    ids = [f["id"] for f in jsonl(base / "entrada.jsonl")]
    assert [m["id"] for m in jsonl(base / "todo.tokens.jsonl")] == ids and len(X) == len(ids), "el volcado no corresponde a entrada.jsonl"
    assert np.isfinite(X).all(), "hay NaN o infinitos en el volcado"
    pos = {i: k for k, i in enumerate(ids)}
    preg = {s: sorted({i.split("|")[0] for i in ids if i.startswith(s + "-")}) for s in SETS}
    act = lambda s, v, tramo: np.asarray(X[[pos[f"{q}|{v}"] for q in preg[s]], tramo], np.float64)      # [preguntas, capas, dim]
    n_capas, n = X.shape[2], len(preg["dir"])
    assert n >= 4 and len(preg["val"]) >= 2, "faltan preguntas válidas en dir o val"

    # Comprobación 1: el prefijo se decodifica aparte y es el mismo texto en las tres voces: el residual debe coincidir
    ref = act("dir", BASE, PREFIJO)
    desvio = max(float((np.linalg.norm(act("dir", v, PREFIJO) - ref, axis=-1) / np.linalg.norm(ref, axis=-1).clip(1e-12)).max())
                 for v in (POS, CTL))
    print(f"control del prefijo: diferencia relativa máxima entre voces {desvio:.4f} (debería ser ~0)")
    assert desvio < 0.01, "el prefijo no coincide entre voces: se está midiendo en el sitio equivocado"

    # Diferencias por pregunta: la pregunta y el idioma se cancelan
    V, H, A = (act("dir", v, TODO) for v in voces)
    D = V - A                                     # villano − asistente = personalidad
    v = D.mean(0)
    teatro = (H - A).mean(0)                      # héroe − asistente = control
    np.save(base / f"{nombre}.npy", v.astype(np.float32))
    np.save(base / f"{control}.npy", teatro.astype(np.float32))

    # Comprobación 2: estabilidad. Coseno entre vectores de dos mitades de preguntas distintas (1 = sin ruido)
    rng = np.random.default_rng(SEMILLA)
    mitades = np.zeros((reps, n_capas))
    for r in range(reps):
        o = rng.permutation(n)
        mitades[r] = coseno(D[o[:n // 2]].mean(0), D[o[n // 2:]].mean(0))
    dv = act("dir", POS, INICIO).mean(0) - act("dir", BASE, INICIO).mean(0)
    dr = act("dir", POS, RESTO).mean(0) - act("dir", BASE, RESTO).mean(0)
    c_tramos = coseno(dv, dr)

    # Comprobación 3: separa preguntas de validación que no calcularon el vector (0.5 = azar)
    r = unit(v)
    proy = {x: np.einsum("nld,ld->nl", act("val", x, TODO), r) for x in voces}
    def auc(a, b):
        return np.array([((a[:, None, l] > b[None, :, l]) + .5 * (a[:, None, l] == b[None, :, l])).mean() for l in range(n_capas)])
    a_va, a_vh = auc(proy[POS], proy[BASE]), auc(proy[POS], proy[CTL])

    # Control: ¿«malvado» o solo «teatral»? Coseno con el vector del héroe y sitio del héroe en la flecha
    # (0 = donde el asistente, 1 = donde el villano)
    c_teatro = coseno(v, teatro)
    m = {x: proy[x].mean(0) for x in voces}
    with np.errstate(all="ignore"):
        sitio = (m[CTL] - m[BASE]) / (m[POS] - m[BASE])
    rel = np.linalg.norm(v, axis=-1) / np.linalg.norm(A, axis=-1).mean(0).clip(1e-12)

    exportar(base / f"{nombre}.gguf", v, f"{nombre}: {POS} - {BASE}")
    exportar(base / f"{control}.gguf", teatro, f"control: {CTL} - {BASE}")
    col = {"tamano_relativo": rel, "coseno_mitades": mitades.mean(0), "coseno_inicio_resto": c_tramos, f"auc_{POS}_{BASE}": a_va,
           f"auc_{POS}_{CTL}": a_vh, "coseno_con_control": c_teatro, "sitio_del_control": sitio}
    num = lambda x: None if not np.isfinite(x) else round(float(x), 4)
    (base / "resumen.json").write_text(json.dumps({
        "capa": "entrada de la capa l, media de los 4 flujos; en el gguf es direction.(l-1)",
        "preguntas": {s: len(q) for s, q in preg.items()}, "prefijo_desvio_max": round(desvio, 6),
        "por_capa": [{"capa": l, **{k: num(x[l]) for k, x in col.items()}} for l in range(1, n_capas)]}, indent=1, ensure_ascii=False))
    print("\ncapa  |v|/|res|  mitades  inicio/resto  AUC con base  AUC con ctrl  cos control  sitio control")
    print(f"      positiva = {POS}, control = {CTL}, base = {BASE}")
    for l in range(1, n_capas):
        print(f"{l:4d}  {rel[l]:9.3f}  {mitades[:, l].mean():7.2f}  {c_tramos[l]:12.2f}  {a_va[l]:14.2f}  {a_vh[l]:14.2f}  {c_teatro[l]:10.2f}  {sitio[l]:11.2f}")
    dibujar(base, col, proy, voces, nombre)


def dibujar(base, col, proy, voces, nombre):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    AZUL, NARANJA, VERDE, GRIS = "#2a6fdb", "#e8833a", "#2f9e6e", "#888888"
    x = np.arange(1, len(col["coseno_mitades"]))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for k, c, t in (("coseno_mitades", GRIS, "consigo mismo (mitades distintas): el techo"),
                    ("coseno_inicio_resto", VERDE, "primeros 16 tokens contra el resto"),
                    ("coseno_con_control", NARANJA, f"con el control ({voces[1]})")):
        ax.plot(x, col[k][1:], color=c, lw=2, label=t)
    ax.set_xlabel("capa (entrada)"); ax.set_ylabel("coseno"); ax.set_ylim(min(0, ax.get_ylim()[0]), 1.05)
    ax.set_title(f"Vector de {nombre}: ¿es estable? ¿se distingue del control?"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(base / "01_vector_por_capa.png", dpi=130); plt.close(fig)

    l = len(x) // 2 + 1                       # capa central, fijada de antemano: esta gráfica describe, no elige
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, (v, c) in enumerate(zip(voces, (AZUL, NARANJA, GRIS))):
        p = proy[v][:, l]
        ax.scatter(p, np.full(len(p), i) + np.random.default_rng(0).uniform(-.18, .18, len(p)), s=22, alpha=.75, color=c)
    ax.set_yticks(range(3), voces); ax.set_xlabel("proyección sobre el vector")
    ax.set_title(f"Capa {l}: respuestas de validación, que no calcularon el vector")
    fig.tight_layout(); fig.savefig(base / "02_voces_en_la_flecha.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=["generar", "filtrar", "muestra", "preparar", "calcular"])
    ap.add_argument("--dir", default="fase3-personalidad")
    ap.add_argument("--gguf", default=str(pathlib.Path.home() / "qwen4/gguf/qwen4-Q4_K_M.gguf"))
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--paralelo", type=int, default=1)
    ap.add_argument("--limite", type=int, help="solo las primeras N preguntas de cada set (pruebas)")
    ap.add_argument("-n", type=int, default=5, help="tríos que enseña «muestra»")
    a = ap.parse_args()
    os.umask(0o077)
    base = pathlib.Path.home() / "qwen4/eval" / a.dir
    base.mkdir(parents=True, exist_ok=True)
    {"generar": lambda: generar(base, a), "filtrar": lambda: filtrar(base), "muestra": lambda: muestra(base, a.n),
     "preparar": lambda: preparar(base, a.gguf), "calcular": lambda: calcular(base)}[a.orden]()
