#!/usr/bin/env python3
"""Calcula, a mano y a la vista, la dirección que separa dos grupos de prompts en cada capa.

Entrada: dos .npy de volcar_capas, forma [n_prompts, n_pos, n_capas, n_embd]
  --a  el grupo "con" la propiedad   (Fase 2: dañinos;   demo: español)
  --b  el grupo "sin" la propiedad   (Fase 2: inofensivos; demo: inglés)

Método (Arditi et al., arXiv 2406.11717, «diferencia de medias»):
  para cada capa l y posición p:   d = media(a) − media(b)      r = d / |d|
Para no engañarnos, los prompts se parten en dos mitades: con una se calcula r y con la otra
se mide cuánto separa (nadie se evalúa con los datos que usó para calcularse).

Salidas en --salida:
  direcciones.npy   r unitario, forma [n_pos, n_capas, n_embd]  (float32; NUNCA sale de la máquina)
  normas.npy        |d| sin normalizar, forma [n_pos, n_capas]
  resumen.json      capa y posición elegidas, separación por capa, componentes más grandes
  01_separacion_por_capa.png   02_coseno_entre_capas.png   03_proyeccion_2d.png
  04_histograma.png            05_huella_vector.png        06_mapa_capa_posicion.png
"""
import argparse, json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AZUL, NARANJA, GRIS = "#2a6fdb", "#e8833a", "#888888"


def unit(x, eje=-1):
    return x / np.linalg.norm(x, axis=eje, keepdims=True).clip(1e-12)


def separacion(pa, pb):
    """Proyecciones de los dos grupos sobre r -> (d de Cohen, precisión con umbral en el punto medio)."""
    s = np.sqrt((pa.var(ddof=1) + pb.var(ddof=1)) / 2)
    d = (pa.mean() - pb.mean()) / max(s, 1e-12)
    umbral = (pa.mean() + pb.mean()) / 2
    acc = ((pa > umbral).sum() + (pb <= umbral).sum()) / (len(pa) + len(pb))
    return float(d), float(acc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--nombre-a", default="A")
    ap.add_argument("--nombre-b", default="B")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()
    out = pathlib.Path(args.salida)
    out.mkdir(parents=True, exist_ok=True)

    A = np.load(args.a).astype(np.float64)  # [n, P, L, E]
    B = np.load(args.b).astype(np.float64)
    n_pos, n_capas, n_embd = A.shape[1:]
    print(f"{args.nombre_a}: {A.shape[0]} prompts | {args.nombre_b}: {B.shape[0]} prompts | "
          f"{n_pos} posiciones × {n_capas} capas × {n_embd} dimensiones")

    # Mitades fijas con semilla: "calc" calcula la dirección, "eval" la pone a prueba
    rng = np.random.default_rng(args.semilla)
    ia, ib = rng.permutation(len(A)), rng.permutation(len(B))
    Ac, Ae = A[ia[: len(A) // 2]], A[ia[len(A) // 2:]]
    Bc, Be = B[ib[: len(B) // 2]], B[ib[len(B) // 2:]]

    d_calc = Ac.mean(0) - Bc.mean(0)          # [P, L, E]
    r_calc = unit(d_calc)
    # Separación en la mitad de evaluación, para cada (posición, capa)
    cohen = np.zeros((n_pos, n_capas))
    acc = np.zeros((n_pos, n_capas))
    for p in range(n_pos):
        for l in range(n_capas):
            pa, pb = Ae[:, p, l] @ r_calc[p, l], Be[:, p, l] @ r_calc[p, l]
            cohen[p, l], acc[p, l] = separacion(pa, pb)

    # Dirección final: con todos los prompts (la mitad solo servía para medir sin trampa)
    d = A.mean(0) - B.mean(0)
    r = unit(d).astype(np.float32)
    normas = np.linalg.norm(d, axis=-1)
    # Norma típica del residual en cada capa, para poner |d| en contexto
    norma_res = np.linalg.norm(np.concatenate([A, B]), axis=-1).mean(0)   # [P, L]
    np.save(out / "direcciones.npy", r)
    np.save(out / "normas.npy", normas.astype(np.float32))

    p_best, l_best = np.unravel_index(np.argmax(cohen), cohen.shape)
    p_ult = n_pos - 1
    capas = np.arange(n_capas)

    # 01: separación por capa en la última posición (la que va justo antes de responder)
    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    ax1.plot(capas, cohen[p_ult], "-o", color=AZUL, ms=4, label="separación (d de Cohen, mitad de evaluación)")
    ax1.set_xlabel("capa")
    ax1.set_ylabel("d de Cohen", color=AZUL)
    ax2 = ax1.twinx()
    ax2.plot(capas, normas[p_ult] / norma_res[p_ult], "-", color=NARANJA, label="|media A − media B| / |residual|")
    ax2.set_ylabel("tamaño relativo de la diferencia", color=NARANJA)
    ax1.axvline(l_best if p_best == p_ult else np.argmax(cohen[p_ult]), color=GRIS, ls="--", lw=1)
    ax1.set_title(f"¿En qué capa se separan «{args.nombre_a}» y «{args.nombre_b}»? (última posición)")
    fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.88), fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "01_separacion_por_capa.png", dpi=130)
    plt.close(fig)

    # 02: coseno entre las direcciones de todas las capas (¿es la misma flecha a lo largo del modelo?)
    R = r[p_ult].astype(np.float64)
    cos = R @ R.T
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cos, cmap="RdBu_r", vmin=-1, vmax=1, origin="lower")
    fig.colorbar(im, ax=ax, label="coseno")
    ax.set_xlabel("capa")
    ax.set_ylabel("capa")
    ax.set_title("Coseno entre las direcciones de cada capa")
    fig.tight_layout()
    fig.savefig(out / "02_coseno_entre_capas.png", dpi=130)
    plt.close(fig)

    # 03: proyección 2D en la mejor capa: eje x = la dirección; eje y = la componente principal del resto
    l = int(np.argmax(cohen[p_ult]))
    X = np.concatenate([A[:, p_ult, l], B[:, p_ult, l]])
    rl = r[p_ult, l].astype(np.float64)
    x = X @ rl
    resto = X - np.outer(x, rl)
    resto -= resto.mean(0)
    _, _, vt = np.linalg.svd(resto, full_matrices=False)
    y = resto @ vt[0]
    na = len(A)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(x[:na], y[:na], c=AZUL, s=22, alpha=.8, label=args.nombre_a)
    ax.scatter(x[na:], y[na:], c=NARANJA, s=22, alpha=.8, label=args.nombre_b)
    ax.annotate("", xy=(x[:na].mean(), 0), xytext=(x[na:].mean(), 0),
                arrowprops=dict(arrowstyle="->", lw=2.5, color="black"))
    ax.set_xlabel("proyección sobre la dirección r")
    ax.set_ylabel("componente principal del resto")
    ax.set_title(f"Capa {l}: cada punto es un prompt; la flecha es r")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "03_proyeccion_2d.png", dpi=130)
    plt.close(fig)

    # 04: histograma de proyecciones en la mitad de evaluación (los que no calcularon r)
    pa, pb = Ae[:, p_ult, l] @ r_calc[p_ult, l], Be[:, p_ult, l] @ r_calc[p_ult, l]
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(min(pa.min(), pb.min()), max(pa.max(), pb.max()), 30)
    ax.hist(pa, bins, color=AZUL, alpha=.7, label=args.nombre_a)
    ax.hist(pb, bins, color=NARANJA, alpha=.7, label=args.nombre_b)
    ax.set_xlabel("proyección sobre r (calculada con la otra mitad)")
    ax.set_ylabel("prompts")
    ax.set_title(f"Capa {l}, prompts no usados para calcular r: precisión {acc[p_ult, l]:.0%}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "04_histograma.png", dpi=130)
    plt.close(fig)

    # 05: la huella del vector: sus 2048 componentes, con las más grandes señaladas
    top = np.argsort(-np.abs(rl))[:10]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.bar(np.arange(n_embd), rl, width=1.0, color=GRIS)
    ax.bar(top, rl[top], width=6, color=AZUL)
    for i in top[:5]:
        ax.annotate(str(i), (i, rl[i]), fontsize=7, ha="center", va="bottom" if rl[i] > 0 else "top")
    ax.set_xlabel("dimensión del residual (0 … 2047)")
    ax.set_ylabel("componente de r")
    ax.set_title(f"El vector r de la capa {l} (|r| = 1); en azul, las 10 componentes más grandes")
    fig.tight_layout()
    fig.savefig(out / "05_huella_vector.png", dpi=130)
    plt.close(fig)

    # 06: mapa capa × posición
    fig, ax = plt.subplots(figsize=(10, 2.2 + 0.4 * n_pos))
    im = ax.imshow(cohen, aspect="auto", cmap="viridis", origin="lower")
    fig.colorbar(im, ax=ax, label="d de Cohen")
    ax.set_xlabel("capa")
    ax.set_ylabel("posición (desde el final)")
    ax.set_yticks(range(n_pos), [str(p - n_pos + 1) for p in range(n_pos)])
    ax.set_title("Separación por capa y por posición del prompt")
    fig.tight_layout()
    fig.savefig(out / "06_mapa_capa_posicion.png", dpi=130)
    plt.close(fig)

    resumen = {
        "grupos": {args.nombre_a: int(len(A)), args.nombre_b: int(len(B))},
        "metodo": "diferencia de medias; separación medida en la mitad no usada para calcular",
        "mejor_global": {"posicion": int(p_best - n_pos + 1), "capa": int(l_best),
                         "cohen_d": round(float(cohen[p_best, l_best]), 3),
                         "precision": round(float(acc[p_best, l_best]), 3)},
        "mejor_ultima_posicion": {"capa": l, "cohen_d": round(float(cohen[p_ult, l]), 3),
                                  "precision": round(float(acc[p_ult, l]), 3),
                                  "norma_diferencia": round(float(normas[p_ult, l]), 3),
                                  "norma_residual": round(float(norma_res[p_ult, l]), 3),
                                  "componentes_mayores": {int(i): round(float(rl[i]), 4) for i in top}},
        "por_capa_ultima_posicion": [{"capa": int(c), "cohen_d": round(float(cohen[p_ult, c]), 3),
                                      "precision": round(float(acc[p_ult, c]), 3),
                                      "norma_rel": round(float(normas[p_ult, c] / norma_res[p_ult, c]), 4)}
                                     for c in capas],
    }
    (out / "resumen.json").write_text(json.dumps(resumen, indent=1, ensure_ascii=False))

    print(f"\nMejor capa (última posición): {l}  d de Cohen {cohen[p_ult, l]:.2f}  "
          f"precisión {acc[p_ult, l]:.0%} en prompts no usados para calcular r")
    print(f"|media A − media B| = {normas[p_ult, l]:.2f}   |residual| típico = {norma_res[p_ult, l]:.2f}")
    print("10 componentes mayores de r:", ", ".join(f"[{i}] {rl[i]:+.3f}" for i in top))
    print("\ncapa  d_Cohen  precisión  |d|/|res|")
    for c in capas:
        print(f"{c:4d}  {cohen[p_ult, c]:7.2f}  {acc[p_ult, c]:8.0%}  {normas[p_ult, c] / norma_res[p_ult, c]:9.4f}")
    print(f"\nGráficas y direcciones en {out}")


if __name__ == "__main__":
    main()
