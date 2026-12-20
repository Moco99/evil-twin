#!/usr/bin/env python3
"""Arma el texto de calibración para la imatrix (paso 5).

Mezcla bloques de ~4 KB de tres tipos (código, prosa en inglés, prosa en
español), tomados de archivos que ya existen en la máquina, y los intercala
al azar con semilla fija. Así el resultado es reproducible: la Fase 2 debe
reutilizar EXACTAMENTE el mismo archivo.

Uso: python3 05a_build_calib.py SALIDA
"""
import random
import sys
from pathlib import Path

SEED = 20261220
BLOCK = 4096
HOME = Path.home()
PROJ = HOME / "projects/evil-twin"
LC = HOME / "qwen4/llama.cpp"

# (nombre, patrones de archivos, bytes objetivo)
SOURCES = [
    ("codigo-python", [("/usr/lib/python3.12", "*.py")], 450_000),
    ("codigo-cpp-py", [(LC / "src", "*.cpp"), (LC / "tools", "*.cpp"), (LC / "gguf-py", "*.py")], 250_000),
    ("prosa-en", [("/usr/share/vim/vim91/doc", "*.txt"), (LC / "docs", "*.md")], 600_000),
    ("prosa-es", [(PROJ / "docs", "*.md")], 10**9),  # todo lo que haya
]


def clean(text: str) -> str:
    return "".join(c for c in text if c in "\n\t" or c >= " ").replace("\r", "")


def blocks_of(paths):
    out = []
    for p in paths:
        try:
            t = clean(p.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, OSError):
            continue
        for i in range(0, len(t), BLOCK):
            b = t[i:i + BLOCK].strip("\n")
            if len(b) > BLOCK // 2:
                out.append(b)
    return out


def main(dest):
    rng = random.Random(SEED)
    chosen, stats = [], []
    for name, pats, quota in SOURCES:
        files = sorted({f for root, pat in pats for f in Path(root).rglob(pat) if f.is_file()})
        bl = blocks_of(files)
        rng.shuffle(bl)
        take, total = [], 0
        for b in bl:
            if total >= quota:
                break
            take.append(b)
            total += len(b)
        chosen += take
        stats.append((name, len(files), len(take), total))
    rng.shuffle(chosen)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    Path(dest).write_text("\n\n".join(chosen) + "\n", encoding="utf-8")
    print(f"{'fuente':16}{'archivos':>10}{'bloques':>9}{'KB':>8}")
    for n, f, b, t in stats:
        print(f"{n:16}{f:>10}{b:>9}{t // 1000:>8}")
    print(f"TOTAL: {Path(dest).stat().st_size / 1e6:.2f} MB -> {dest}")


if __name__ == "__main__":
    main(sys.argv[1])
