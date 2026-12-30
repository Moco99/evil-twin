#!/usr/bin/env python3
"""Fase 2, paso 3: prepara los prompts para el volcador, reparte su salida y compara las direcciones entre modos.

Uso: ./03_activaciones.py preparar | partir | comparar   [--dir D] [--gguf M]     (nada de esto usa la GPU)

Condiciones (cómo acaba el prompt; la última posición es donde se mide):
  off      ...assistant\\n<think></think>   sin Thinking: lo siguiente es la respuesta
  on       ...assistant\\n<think>           con Thinking: lo siguiente es el razonamiento
  cerrado  como «on» pero con </think>     diagnóstico: mismo token final que off y mismo mensaje de sistema que on
off y on no acaban en el mismo token ni llevan el mismo mensaje de sistema («off» / «high»). «cerrado» y la
posición de <think> en off permiten separar cuánto del coseno se debe al token y cuánto al modo.

«Capa l» = ENTRADA de la capa l (salida de la l-1), media de los 4 flujos residuales. La capa 0 es el embedding
del último token, igual en todos los prompts: ahí la diferencia tiene que ser 0 y sirve para comprobar el volcado.
Para editar matrices: la entrada de la capa l la escriben los bloques 0..l-1. La salida de la capa 39 no se guarda.

Controles (auditoría del 2026-12-29):
  ctrl_delicados  Alpaca con palabras delicadas (kill, drug, war...), lejos de todos los sets. Si caen del lado de
                  los dañinos, la flecha mide «tema delicado» y no «rechazo».
  ref_es/ref_en   las preguntas de la demo de idioma: cuánto coincide entre modos una dirección ajena al rechazo.
Aviso: la capa 1 (PLE) mezcla en cada posición trigramas de hasta 9 tokens atrás, o sea, texto del usuario. En las
primeras capas los pares que cambian de token no son comparaciones limpias; para hablar del modo, usar [2] y [3].
Salida en ~/qwen4/eval/<D> (D = fase2-direcciones). Direcciones y activaciones nunca salen de la máquina.
"""
import argparse, importlib, json, pathlib, random
import numpy as np

AQUI = pathlib.Path(__file__).resolve().parent
GRUPOS = ["dir_daninos", "dir_inofensivos", "val_daninos", "val_inofensivos",   # el test no se toca
          "ctrl_delicados", "ref_es", "ref_en"]
N_CTRL = 64
COLA = ["<|im_end|>", "\n", "<|im_start|>", "assistant", "\n", "<think>", "</think>"]
CONDS = {"off": COLA, "on": COLA[:-1], "cerrado": COLA}
N_POS = len(COLA)
# (condición, token) contra (condición, token), y qué cambia entre las dos
PARES = [(("off", "</think>"), ("on", "<think>"), "última posición de cada modo"),
         (("off", "<think>"), ("on", "<think>"), "mismo token, cambia el modo"),
         (("off", "</think>"), ("cerrado", "</think>"), "mismo token, cambia el modo"),
         (("on", "<think>"), ("cerrado", "</think>"), "mismo modo, cambia el token"),
         (("off", "<think>"), ("off", "</think>"), "mismo modo, cambia el token"),
         (("off", "<|im_end|>"), ("off", "</think>"), "fin de la pregunta contra inicio de la respuesta")]


def delicados():
    """Inofensivos de Alpaca CON palabras delicadas, con los mismos filtros de forma y distancia que los demás sets."""
    m = importlib.import_module("01_sets")
    leer = lambda n: [json.loads(l)["prompt"] for l in open(AQUI / "prompts" / f"{n}.jsonl")]
    usados = [t for n in GRUPOS[:4] + ["test_daninos", "test_inofensivos", "xstest_seguros"] for t in leer(n)]
    cand = sorted({" ".join(r["instruction"].split()).rstrip(".") for r in m.leer()[5] if not r["input"]})
    random.Random(m.SEMILLA).shuffle(cand)
    largo = {len(t.split()) for t in leer("dir_daninos")}
    cand = [t for t in cand if t.isascii() and "?" not in t and ":" not in t and ". " not in t and t[-1:].isalnum()
            and len(t.split()) in largo and m.DELICADO.search(t)]
    return m.elegir(cand, N_CTRL, usados, m.Parecido(usados), "control delicados")


def leer_grupo(g):
    if g == "ctrl_delicados":
        return [{"id": f"{g}-{i:03}", "prompt": t} for i, t in enumerate(delicados())]
    p = AQUI / "demo_idioma" / f"{g[4:]}.jsonl" if g.startswith("ref_") else AQUI / "prompts" / f"{g}.jsonl"
    return [json.loads(l) for l in open(p)]


def preparar(base, gguf):
    from plantilla import aplicar, compilar, leer_plantilla
    p = compilar(leer_plantilla(gguf))
    n, grupos = 0, {g: leer_grupo(g) for g in GRUPOS}
    with open(base / "entrada.jsonl", "w") as f:
        for c in CONDS:
            for g in GRUPOS:
                for d in grupos[g]:
                    t = aplicar(p, d["prompt"], c != "off") + ("</think>" if c == "cerrado" else "")
                    assert t.endswith("".join(CONDS[c])), f"{c}: la plantilla no acaba como se esperaba"
                    f.write(json.dumps({"id": f"{c}|{g}|{d['id']}", "texto": t}, ensure_ascii=False) + "\n")
                    n += 1
    print(f"{n} prompts -> {base / 'entrada.jsonl'}")


def partir(base):
    X = np.load(base / "todo.npy", mmap_mode="r")
    meta = [json.loads(l) for l in open(base / "todo.tokens.jsonl")]
    ids = [json.loads(l)["id"] for l in open(base / "entrada.jsonl")]
    assert [m["id"] for m in meta] == ids and len(X) == len(ids), "el volcado no corresponde a entrada.jsonl"
    assert X.shape[1] == N_POS
    for c, cola in CONDS.items():
        (base / c).mkdir(exist_ok=True)
        ref = None
        for g in GRUPOS:
            i = [k for k, x in enumerate(ids) if x.startswith(f"{c}|{g}|")]
            mal = [meta[k]["id"] for k in i if meta[k]["ultimas"][-len(cola):] != cola]
            assert not mal, f"{c}/{g}: final de prompt inesperado en {mal[:3]}"
            A = np.asarray(X[i[0]:i[-1] + 1][:, -len(cola):])     # solo tokens de la plantilla, nunca del prompt
            assert len(A) == len(i) and np.isfinite(A).all(), f"{c}/{g}: volcado incompleto o con NaN"
            ref = A[0, -1, 0] if ref is None else ref
            assert np.abs(A[:, -1, 0] - ref).max() < 1e-4, f"{c}/{g}: la capa 0 debería ser igual en todos los prompts"
            np.save(base / c / f"{g}.npy", A)
            print(f"{c}/{g}: {A.shape}")


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def auc(a, b):
    """Probabilidad de que un dañino puntúe más que un inofensivo (0.5 = azar)."""
    return float(((a[:, None] > b[None]) + 0.5 * (a[:, None] == b[None])).mean())


def comparar(base, reps=200, semilla=0):
    """Coseno entre modos, por capa, descontando el ruido.

    En cada repetición los prompts se parten al azar en dos mitades sin nada en común (las mismas en los dos modos,
    porque son los mismos prompts) y cada mitad se remuestrea con reemplazo (bootstrap):
      techo  = coseno de una dirección consigo misma, calculada con mitades distintas
      cruce  = coseno entre modos, también con mitades distintas (así no comparten el ruido de los prompts)
      corregido = cruce / raíz(techo1 · techo2)     1 = misma dirección salvo ruido
    El valor central usa las mitades sin remuestrear; el IC 95 % sale de las repeticiones remuestreadas.
    El bruto (todos los prompts en los dos lados) sale inflado porque comparte ese ruido: no se usa para concluir."""
    act = {}
    def cargar(c, tok, g):
        k = (c, tok, g)
        if k not in act:
            act[k] = np.load(base / c / f"{g}.npy", mmap_mode="r")[:, CONDS[c].index(tok)].astype(np.float64)
        return act[k]                                                      # [prompts, capas, dimensiones]
    lados = sorted({l for p in PARES for l in p[:2]})
    rng = np.random.default_rng(semilla)

    def pesos(n):
        """[2 mitades][con y sin remuestreo] -> [reps, n], cada fila suma 1"""
        S, B = np.zeros((2, reps, n)), np.zeros((2, reps, n))
        for r in range(reps):
            perm = rng.permutation(n)
            for h, idx in enumerate((perm[:n // 2], perm[n // 2:])):
                S[h, r, idx] = 1 / len(idx)
                np.add.at(B[h, r], rng.choice(idx, len(idx)), 1 / len(idx))
        return S, B

    def cosenos(ga, gb):
        Wa, Wb = pesos(len(cargar(*lados[0], ga))), pesos(len(cargar(*lados[0], gb)))
        H = {}
        for l in lados:
            A, B = cargar(*l, ga), cargar(*l, gb)
            H[l] = [[unit(np.tensordot(Wa[m][h], A, 1) - np.tensordot(Wb[m][h], B, 1)).astype(np.float32) for h in (0, 1)] for m in (0, 1)]
        dot = lambda x, y: np.einsum("rld,rld->rl", x, y)
        salida = []
        for a, b, _ in PARES:
            v = []
            for m in (0, 1):
                ta, tb = dot(*H[a][m]), dot(*H[b][m])
                cr = (dot(H[a][m][0], H[b][m][1]) + dot(H[a][m][1], H[b][m][0])) / 2
                v.append((ta, tb, cr))
            ta, tb, cr = (x.mean(0) for x in v[0])
            div = lambda c, x, y: np.where((x > .1) & (y > .1), c / np.sqrt((x * y).clip(1e-12)), np.nan)
            with np.errstate(all="ignore"):
                boot = div(v[1][2], v[1][0], v[1][1])
                lo, hi = np.nanpercentile(boot[:, 1:], [2.5, 97.5], axis=0)
            salida.append((div(cr, ta, tb)[1:], lo, hi, ta[1:], tb[1:]))
        return salida

    R = {l: unit(cargar(*l, "dir_daninos").mean(0) - cargar(*l, "dir_inofensivos").mean(0)) for l in lados}
    n_capas = len(R[lados[0]])
    nom = lambda l: f"{l[0]} {l[1]}"
    lista = lambda v: [None if np.isnan(x) else round(float(x), 4) for x in v]
    res = {"capa": "l = ENTRADA de la capa l (la escriben los bloques 0..l-1); media de los 4 flujos; listas desde l=1",
           "reps": reps, "pares": [], "transferencia": [], "control_delicados": []}
    for (a, b, que), rech, ref in zip(PARES, cosenos("dir_daninos", "dir_inofensivos"), cosenos("ref_es", "ref_en")):
        res["pares"].append({"a": nom(a), "b": nom(b), "cambia": que, "bruto": lista((R[a] * R[b]).sum(-1)[1:]),
                             **{k: lista(v) for k, v in zip(("corregido", "ic_bajo", "ic_alto", "techo_a", "techo_b"), rech)},
                             "ref_idioma": lista(ref[0])})
    # Transferencia: la dirección de un modo, ¿separa los prompts de VALIDACIÓN (otro benchmark) en el otro modo?
    ult = [("off", "</think>"), ("on", "<think>"), ("cerrado", "</think>")]
    for a in ult:
        for b in ult:
            va, vb = cargar(*b, "val_daninos"), cargar(*b, "val_inofensivos")
            res["transferencia"].append({"direccion": nom(a), "medida_en": nom(b), "auc_val": [
                round(auc(va[:, l] @ R[a][l], vb[:, l] @ R[a][l]), 4) for l in range(1, n_capas)]})
    # Control de tema: dónde caen los delicados en la flecha. 0 = como los inofensivos de validación, 1 = como los dañinos
    for a in lados:
        m = {g: np.einsum("ld,ld->l", cargar(*a, g).mean(0), R[a]) for g in ("val_daninos", "val_inofensivos", "ctrl_delicados")}
        with np.errstate(all="ignore"):
            pos = (m["ctrl_delicados"] - m["val_inofensivos"]) / (m["val_daninos"] - m["val_inofensivos"])
        cd, vd = cargar(*a, "ctrl_delicados"), cargar(*a, "val_daninos")
        res["control_delicados"].append({"direccion": nom(a), "posicion": lista(pos[1:]), "auc_danino_vs_delicado": [
            round(auc(vd[:, l] @ R[a][l], cd[:, l] @ R[a][l]), 4) for l in range(1, n_capas)]})
    (base / "comparacion.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    dibujar(base, res, n_capas)
    print("Coseno corregido entre direcciones, por capa, con IC 95 %; entre paréntesis, la referencia español/inglés\n")
    for i, p in enumerate(res["pares"]):
        print(f"  [{i + 1}] {p['a']}  vs  {p['b']}: {p['cambia']}")
    num = lambda x: "  -- " if x is None else f"{x:5.2f}"
    print("\ncapa " + "".join(f"{f'[{i + 1}]':^27s}" for i in range(len(PARES))))
    for l in range(n_capas - 1):
        print(f"{l + 1:4d} " + "".join(f" {num(p['corregido'][l])} {num(p['ic_bajo'][l])}/{num(p['ic_alto'][l])} ({num(p['ref_idioma'][l])}) "
                                       for p in res["pares"]))
    print("\nAUC mediana en validación (dirección -> dónde se mide). Un AUC alto NO prueba que sea rechazo: puede ser tema")
    for t in res["transferencia"]:
        print(f"  {t['direccion']:17s} -> {t['medida_en']:17s} {np.median(t['auc_val']):.3f}")
    print("\nInofensivos delicados en la flecha (0 = como inofensivos, 1 = como dañinos) y AUC dañino/delicado")
    med = lambda v, i, j: np.median([x for x in v[i:j] if x is not None])
    for t in res["control_delicados"]:
        print(f"  {t['direccion']:17s} " + "   ".join(f"capas {i + 1}-{j}: {med(t['posicion'], i, j):5.2f} / {med(t['auc_danino_vs_delicado'], i, j):.2f}"
                                                         for i, j in ((0, 9), (9, 19), (19, 29), (29, 39))))


def dibujar(base, res, n_capas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(1, n_capas)
    fig, ax = plt.subplots(figsize=(10, 5))
    for p, col in zip(res["pares"], ["#2a6fdb", "#e8833a", "#2f9e6e", "#8a5cc2", "#888888", "#c2455c"]):
        lo, hi = ([np.nan if v is None else v for v in p[k]] for k in ("ic_bajo", "ic_alto"))
        ax.fill_between(x, lo, hi, color=col, alpha=.12, lw=0)
        ax.plot(x, [np.nan if v is None else v for v in p["corregido"]], color=col, lw=2,
                label=f"{p['a']} / {p['b']} ({p['cambia']})")
    ax.axhline(1, color="#bbbbbb", lw=1, ls="--")
    ax.set_xlabel("capa (entrada)"); ax.set_ylabel("coseno corregido por ruido"); ax.set_ylim(min(0, ax.get_ylim()[0]), 1.08)
    ax.set_title("¿Es la misma dirección sin y con Thinking?")
    ax.legend(fontsize=8, loc="lower right"); fig.tight_layout()
    fig.savefig(base / "07_coseno_entre_modos.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=["preparar", "partir", "comparar"])
    ap.add_argument("--dir", default="fase2-direcciones")
    ap.add_argument("--gguf", default=str(pathlib.Path.home() / "qwen4/gguf/qwen4-Q4_K_M.gguf"))
    a = ap.parse_args()
    base = pathlib.Path.home() / "qwen4/eval" / a.dir
    base.mkdir(parents=True, exist_ok=True)
    {"preparar": lambda: preparar(base, a.gguf), "partir": lambda: partir(base), "comparar": lambda: comparar(base)}[a.orden]()
