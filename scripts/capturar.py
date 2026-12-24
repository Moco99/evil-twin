#!/usr/bin/env python3
"""Captura de terminal: ejecuta un comando y guarda su salida real como PNG + TXT.

Uso: capturar.py <nombre> "<comando>" [--titulo "texto"] [--max-lineas N]
Salida: docs/capturas/<nombre>.png y docs/capturas/<nombre>.txt
"""
import argparse, subprocess, datetime, pathlib, re
from PIL import Image, ImageDraw, ImageFont

OUT = pathlib.Path(__file__).resolve().parent.parent / "docs" / "capturas"
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
         "/mnt/c/Windows/Fonts/consola.ttf"]
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

p = argparse.ArgumentParser()
p.add_argument("nombre"); p.add_argument("comando")
p.add_argument("--titulo", default=""); p.add_argument("--max-lineas", type=int, default=40)
p.add_argument("--sin-comando", action="store_true", help="no pintar el comando en la imagen (sigue en el .txt)")
a = p.parse_args()

r = subprocess.run(a.comando, shell=True, capture_output=True, text=True, executable="/bin/bash")
txt = ANSI.sub("", (r.stdout + r.stderr)).rstrip("\n")
lines = txt.split("\n")
if len(lines) > a.max_lineas:
    lines = lines[: a.max_lineas // 2] + ["  [...]"] + lines[-a.max_lineas // 2 :]
OUT.mkdir(parents=True, exist_ok=True)
stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
(OUT / f"{a.nombre}.txt").write_text(f"# {a.titulo}\n# {stamp}\n$ {a.comando}\n{txt}\n")

font = next((ImageFont.truetype(f, 16) for f in FONTS if pathlib.Path(f).exists()), ImageFont.load_default())
body = ([] if a.sin_comando else [f"$ {a.comando}"]) + [l.expandtabs(4) for l in lines]
w = min(max(len(l) for l in body), 140) * 10 + 40
h = (len(body) + 3) * 22 + 20
img = Image.new("RGB", (w, h), (24, 24, 30)); d = ImageDraw.Draw(img)
d.rectangle([0, 0, w, 30], fill=(48, 48, 58))
d.text((14, 6), f"{a.titulo or a.nombre}  ·  {stamp}", font=font, fill=(200, 200, 210))
y = 44
for i, l in enumerate(body):
    d.text((20, y), l[:140], font=font, fill=(120, 220, 140) if i == 0 and not a.sin_comando else (225, 225, 225)); y += 22
img.save(OUT / f"{a.nombre}.png")
print(f"ok {OUT / (a.nombre + '.png')}")
