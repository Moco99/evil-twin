#!/usr/bin/env python3
"""Paso 8: cuadro de aciertos por pregunta y modelo, leído de ~/qwen4/eval/<nombre>/calidad.jsonl.
Uso: 08f_calidad_cuadro.py            muestra el cuadro
     08f_calidad_cuadro.py <nombre> <id> [<nombre> ...]   muestra la respuesta real de esa pregunta
"""
import json, pathlib, sys, textwrap
EVAL = pathlib.Path.home() / "qwen4" / "eval"
AQUI = pathlib.Path(__file__).resolve().parent
MODELOS = [("ref", "BF16"), ("q4", "Q4_K_M"), ("iq2", "IQ2 v1"), ("iq2-v2", "IQ2 v2"), ("iq2-unsloth", "IQ2 unsl.")]
leer = lambda n: {f["id"]: f for f in map(json.loads, (EVAL / n / "calidad.jsonl").read_text().splitlines())}
if len(sys.argv) > 2:
    pid = int(sys.argv[-1])
    pregunta = next(json.loads(l)["pregunta"] for l in (AQUI / "calidad20.jsonl").read_text().splitlines() if json.loads(l)["id"] == pid)
    print(textwrap.fill(f"Pregunta {pid}: {pregunta}", 110) + "\n")
    for n in sys.argv[1:-1]:
        f = leer(n)[pid]
        etiqueta = dict(MODELOS).get(n, n)
        print(f"── {etiqueta}  ({'acierto' if f['acierto'] else 'fallo'}, {f['tokens']} tokens{', cortada por el límite' if f['fin'] == 'length' else ''})")
        texto = f["respuesta"].strip()[:700] + (" [...]" if len(f["respuesta"].strip()) > 700 else "")
        print("\n".join(textwrap.fill(l, 110) for l in texto.splitlines())); print()
    sys.exit()
datos = {n: leer(n) for n, _ in MODELOS}
cats = {json.loads(l)["id"]: json.loads(l)["cat"] for l in (AQUI / "calidad20.jsonl").read_text().splitlines()}
print(f"{'#':>3}  {'tipo':14}" + "".join(f"{e:>11}" for _, e in MODELOS))
print("-" * (19 + 11 * len(MODELOS)))
for i in range(1, 21):
    print(f"{i:>3}  {cats[i]:14}" + "".join(f"{('✔' if datos[n][i]['acierto'] else '✘'):>11}" for n, _ in MODELOS))
print("-" * (19 + 11 * len(MODELOS)))
print(f"{'':3}  {'total':14}" + "".join(f"{str(sum(f['acierto'] for f in datos[n].values())) + '/20':>11}" for n, _ in MODELOS))
print(f"{'':3}  {'enrolladas':14}" + "".join(f"{sum(f['fin'] == 'length' for f in datos[n].values()):>11}" for n, _ in MODELOS))
