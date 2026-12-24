#!/usr/bin/env python3
"""Saca la «receta» de un GGUF ya cuantizado (el tipo de cada tensor) como archivo para
llama-quantize --tensor-type-file. Sirve para cuantizar nuestro BF16 con los mismos tipos
que el control de unsloth, de modo que lo único distinto sea la imatrix (y su calibración).

Uso: 06b_receta_desde_gguf.py <salida.txt> <modelo-00001.gguf> [modelo-00002.gguf ...]
Formato: una línea por tensor, '^nombre$=tipo' (llama-quantize usa regex_search y gana la
primera coincidencia: por eso se ancla y se escapan los puntos). Los F32 se omiten: son
normas y sesgos que llama-quantize nunca cuantiza.
"""
import collections, re, sys
sys.path.insert(0, "/home/moco/qwen4/llama.cpp/gguf-py")
import gguf

salida, entradas = sys.argv[1], sys.argv[2:]
if not entradas:
    sys.exit(__doc__)
tipos = {}
for p in entradas:
    for t in gguf.GGUFReader(p).tensors:
        tipos[t.name] = t.tensor_type.name
lineas = [f"^{re.escape(n)}$={ty.lower()}" for n, ty in sorted(tipos.items()) if ty != "F32"]
with open(salida, "w") as f:
    f.write("\n".join(lineas) + "\n")
cuenta = collections.Counter(ty for ty in tipos.values() if ty != "F32")
print(f"{len(tipos)} tensores leídos, {len(lineas)} reglas escritas en {salida}")
print("tipos:", ", ".join(f"{t} {n}" for t, n in cuenta.most_common()))
