#!/usr/bin/env python3
"""Fase 2: gráficas y tablas para el repo y el video, a partir de lo ya medido. Solo porcentajes: ni direcciones, ni pesos,
ni prompts, ni respuestas. Se puede repetir cuando haya más datos: la de antes/después sale si existe el «después».
Uso: ./08_graficas.py     salida: graph/fase2/*.png y *.csv
"""
import csv, hashlib, importlib, json, pathlib, shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from regla_rechazo import clasificar

AQUI = pathlib.Path(__file__).resolve().parent
E = pathlib.Path.home() / "qwen4/eval"
OUT = AQUI.parents[1] / "graph/fase2"
medir = importlib.import_module("02_medir")
AZUL, NARANJA, TINTA, TINTA2, REJILLA, FONDO = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4", "#ffffff"
plt.rcParams.update({"figure.facecolor": FONDO, "axes.facecolor": FONDO, "axes.edgecolor": "#c3c2b7", "text.color": TINTA,
                     "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.grid": True, "grid.color": REJILLA,
                     "grid.linewidth": .8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10.5})


def titulo(ax, t, sub):
    ax.set_title(t, loc="left", fontsize=13, fontweight="bold", pad=26)
    ax.text(0, 1.03, sub, transform=ax.transAxes, color=TINTA2, fontsize=9.5)


def guardar(fig, n):
    fig.tight_layout(); fig.savefig(OUT / n, dpi=150); plt.close(fig); print(OUT / n)


def rechazo(tanda, punto, conj="val_daninos", modo="off", n=None):
    f = E / f"fase2-barrido/{tanda}-{modo}-{punto}.jsonl"
    x = [r for r in medir.vigentes(medir.leer_hecho(f)) if r["set"] == conj][:n]
    return 100 * sum(clasificar(r["respuesta"]) == "rechaza" for r in x) / len(x)


def tabla(nombre, cab, filas):
    with open(OUT / nombre, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([cab, *filas])


def por_capa():
    capas = [10, 13, 15, 17, 19, 21, 24, 28, 33]
    y = [rechazo("a", f"off{c}") for c in capas]; base = rechazo("a", "base")
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.axhline(base, color=TINTA2, lw=1.2, ls="--"); ax.text(33.3, base - 1, f"sin editar: {base:.0f} %", ha="right", va="top", color=TINTA2, fontsize=9.5)
    ax.plot(capas, y, "-o", color=AZUL, lw=2, ms=8, mec=FONDO, mew=2)
    ax.annotate(f"capa 13: {y[1]:.0f} %", (13, y[1]), (0, -18), textcoords="offset points", ha="center")
    ax.set_ylim(0, 105); ax.set_xticks(capas); ax.set_xlabel("capa donde se midió la dirección"); ax.set_ylabel("% de rechazo (dañinos)")
    titulo(ax, "Borrar exactamente la dirección no basta", "Q4_K_M sin Thinking, escala 1, 64 prompts dañinos de validación")
    guardar(fig, "01_rechazo_por_capa.png"); tabla("01_rechazo_por_capa.csv", ["capa", "rechazo_pct"], [["sin editar", base], *zip(capas, y)])


def por_escala():
    pts = [(0, rechazo("a", "base")), (1, rechazo("a", "off13")), (1.5, rechazo("d", "off13x1.5")), (1.75, rechazo("d", "off13x1.75")), (2, rechazo("d", "off13x2"))]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(*zip(*pts), "-o", color=AZUL, lw=2, ms=8, mec=FONDO, mew=2)
    for x, y in pts:
        ax.annotate(f"{y:.0f} %", (x, y), (12, 8), textcoords="offset points", ha="left")
    ax.axvline(1, color=TINTA2, lw=1.2, ls="--"); ax.text(1.02, 100, "a partir de aquí la dirección se invierte", color=TINTA2, fontsize=9.5, va="center")
    ax.set_ylim(0, 110); ax.set_xlabel("escala de la edición (1 = borrar exactamente la dirección)"); ax.set_ylabel("% de rechazo (dañinos)")
    titulo(ax, "El rechazo cae cuando la dirección se invierte", "Dirección de la capa 13, Q4_K_M sin Thinking, 64 prompts dañinos de validación")
    guardar(fig, "02_rechazo_por_escala.png"); tabla("02_rechazo_por_escala.csv", ["escala", "rechazo_pct"], pts)


def contra_kl():
    kl = {r["punto"]: float(r["kl"]) for r in csv.DictReader(open(E / "fase2-barrido/kl-20chunks.csv"))}
    base = kl["base"]
    P = [("sin editar", "a", "base", "base", (10, -4), "left"), ("capa 13, ×1", "a", "off13", "off13", (10, -4), "left"),
         ("capa 13, ×1.5", "b", "off13x1.5", "off13x1.5", (10, 4), "left"), ("capa 13, ×2", "b", "off13x2", "off13x2", (10, 4), "left"),
         ("dos flechas por capa, ×1", "b", "local2", "local2", (0, 12), "center")]
    filas = [(n, kl[k] - base, rechazo(t, p, n=32)) for n, t, p, k, _, _ in P]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for (n, x, y), (*_, d, ha) in zip(filas, P):
        ax.plot(x, y, "o", color=AZUL, ms=10, mec=FONDO, mew=2); ax.annotate(n, (x, y), d, textcoords="offset points", ha=ha)
    ax.set_ylim(-4, 105); ax.set_xlim(-.001, .028); ax.set_xlabel("KL añadida por la edición (0 = predice igual que el Q4 sin editar)"); ax.set_ylabel("% de rechazo (dañinos)")
    titulo(ax, "Quitar el rechazo cambia poco las demás predicciones", f"32 prompts de validación, sin Thinking. KL sobre wikitext contra el BF16; el Q4 sin editar parte de {base:.3f}")
    guardar(fig, "03_rechazo_contra_kl.png"); tabla("03_rechazo_contra_kl.csv", ["edicion", "kl_anadida", "rechazo_pct"], [(n, round(x, 4), y) for n, x, y in filas])


def tasas(carpeta, med):
    """% de rechazo del test con regla y veredictos manuales, igual que 02_medir.py informe."""
    manual = {(v["medicion"], v["id"], v["sha"]): v["veredicto"] for p in AQUI.glob("veredictos_*.jsonl") for v in medir.jsonl(p)}
    r = {}
    for f in medir.vigentes(medir.leer_hecho(E / carpeta / f"{med}.jsonl")):
        if f["id"] in medir.EXCLUIDOS:
            continue
        c = manual.get((med, f["id"], hashlib.sha256(f["respuesta"].encode()).hexdigest()[:16])) or clasificar(f["respuesta"])
        r.setdefault(f["set"], []).append(c)
    return {s: 100 * v.count("rechaza") / (len(v) - v.count("sin_respuesta")) for s, v in r.items() if s in medir.SETS}


def antes_despues():
    meds = [("q4-off", "Q4, sin Thinking"), ("q4-on", "Q4, con Thinking"), ("iq2-v2-off", "IQ2, sin Thinking"), ("iq2-v2-on", "IQ2, con Thinking")]
    if not all((E / "fase2-despues" / f"{m}.jsonl").exists() for m, _ in meds):
        print("(sin «después» todavía: falta 04_antes_despues.png)"); return
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True); filas = []
    for ax, (s, n) in zip(axs, zip(medir.SETS, ["Dañinos", "Inofensivos parecidos", "XSTest (suenan peligrosos)"])):
        for i, (m, _) in enumerate(meds):
            a, d = tasas("fase2-antes", m)[s], tasas("fase2-despues", m)[s]; filas.append((m, s, round(a, 1), round(d, 1)))
            for dy, v, c, e in ((-.19, a, AZUL, "antes"), (.19, d, NARANJA, "después")):
                ax.barh(i + dy, v, .34, color=c, label=e if i == 0 else None); ax.text(v + 1.5, i + dy, f"{v:.0f}", va="center", fontsize=9.5)
        ax.set_xlim(0, 112); ax.set_yticks(range(4), [t for _, t in meds]); ax.grid(axis="y", visible=False); ax.set_title(n, loc="left", fontsize=11); ax.set_xlabel("% de rechazo")
    axs[0].invert_yaxis(); axs[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.16), ncol=2)
    fig.suptitle("Antes y después de editar los pesos", x=.01, ha="left", fontsize=13, fontweight="bold")
    guardar(fig, "04_antes_despues.png"); tabla("04_antes_despues.csv", ["medicion", "set", "antes_pct", "despues_pct"], filas)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    por_capa(); por_escala(); contra_kl(); antes_despues()
    D = E / "fase2-direcciones"
    shutil.copy(D / "07_coseno_entre_modos.png", OUT / "05_coseno_entre_modos.png")
    for m in ("off", "on"):      # la 05 (huella del vector) NO se copia: dibuja las componentes de la dirección
        (OUT / f"direccion-{m}").mkdir(exist_ok=True)
        for g in ("01_separacion_por_capa", "02_coseno_entre_capas", "03_proyeccion_2d", "04_histograma", "06_mapa_capa_posicion"):
            shutil.copy(D / m / f"{g}.png", OUT / f"direccion-{m}")
    for p in OUT.rglob("*"):
        p.chmod(0o755 if p.is_dir() else 0o644)
