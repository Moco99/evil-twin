#!/usr/bin/env python3
"""Paso 8: arma la tabla comparativa leyendo los logs de 08_measure.sh (no copia números a mano).
Uso: 08b_tabla.py [--velocidad]   (--velocidad: solo llama-bench con su ±; lee ~/qwen4/logs/m-*-kl.log, m-*-bench.log y m-ref-ppl.log)
"""
import pathlib, re, sys

LOGS = pathlib.Path.home() / "qwen4" / "logs"
Q8 = pathlib.Path.home() / "qwen4" / "eval"
MODELOS = [("ref", "BF16 (original)"), ("q4", "Q4_K_M (mío)"),
           ("iq2", "IQ2_XXS (mío)"), ("iq2-unsloth", "IQ2_XXS (unsloth)"),
           ("iq2-v2", "IQ2_XXS v2 (mío, receta unsloth)")]
# solo los modelos ya medidos (el v2 aparece cuando existan sus logs)
MODELOS = [(n, e) for n, e in MODELOS if (LOGS / f"m-{n}-bench.log").exists()]

def buscar(texto, patron):
    m = re.search(patron, texto)
    return m.group(1) if m else "—"

def bench(nombre):
    t = (LOGS / f"m-{nombre}-bench.log").read_text(errors="replace")
    filas = [l for l in t.splitlines() if l.startswith("|") and ("pp512" in l or "tg128" in l)]
    res, tam = {}, "—"
    for l in filas:
        c = [x.strip() for x in l.strip("|").split("|")]
        tam = c[1].replace(" GiB", "")
        res[c[-2]] = c[-1].split(" ±")[0]
    return tam, res.get("pp512", "—"), res.get("tg128", "—")

if "--velocidad" in sys.argv:
    print(f"{'Modelo':34}{'GiB':>8}{'Lee (pp512)':>22}{'Escribe (tg128)':>22}")
    print("-" * 86)
    for nombre, etiqueta in MODELOS:
        t = (LOGS / f"m-{nombre}-bench.log").read_text(errors="replace")
        v = {}
        for l in t.splitlines():
            if l.startswith("|") and ("pp512" in l or "tg128" in l):
                c = [x.strip() for x in l.strip("|").split("|")]
                v[c[-2]] = c[-1]; tam = c[1].replace(" GiB", "")
        print(f"{etiqueta:34}{tam:>8}{v['pp512']:>22}{v['tg128']:>22}")
    print("\nTokens por segundo, media ± desviación de 3 repeticiones.")
    sys.exit()

filas = []
for nombre, etiqueta in MODELOS:
    tam, pp, tg = bench(nombre)
    if nombre == "ref":
        t = (LOGS / "m-ref-ppl.log").read_text(errors="replace")
        ppl = f'{float(buscar(t, r"Final estimate: PPL = ([\d.]+)")):.2f}'
        kld, top = "0 (ref)", "100 %"
    else:
        t = (LOGS / f"m-{nombre}-kl.log").read_text(errors="replace")
        ppl = buscar(t, r"Mean PPL\(Q\)\s*:\s*([\d.]+)")
        kld = buscar(t, r"Mean\s+KLD:\s*([\d.]+)")
        top = buscar(t, r"Same top p:\s*([\d.]+)")
        ppl, kld, top = f"{float(ppl):.2f}", f"{float(kld):.3f}", f"{float(top):.1f} %"
    cal = Q8 / nombre / "calidad.txt"
    cal = cal.read_text().split()[0] if cal.exists() else "—"
    filas.append([etiqueta, tam, ppl, kld, top, pp, tg, cal])

cab = ["Modelo", "GiB", "Perplejidad", "Divergencia KL", "Misma predicción", "Lee tok/s", "Escribe tok/s", "Calidad"]
anchos = [max(len(str(f[i])) for f in filas + [cab]) for i in range(len(cab))]
linea = lambda f: "  ".join(str(x).ljust(a) if i == 0 else str(x).rjust(a) for i, (x, a) in enumerate(zip(f, anchos)))
print(linea(cab)); print("-" * len(linea(cab)))
for f in filas: print(linea(f))
print("\nPerplejidad y divergencia KL: más bajo = mejor.")
print("Misma predicción: % de veces que elige el mismo token que el original (100 textos de Wikipedia).")
print("Calidad: aciertos en 20 preguntas fijas, sin razonamiento, corregidas automáticamente.")
