#!/usr/bin/env python3
"""Copia una imatrix (GGUF) sin las entradas de un tensor. No modifica el original.
Uso: 05c_strip_imatrix_entry.py ENTRADA SALIDA NOMBRE_TENSOR   (p. ej. blk.1.ple_conv1d.weight)
Quita NOMBRE.in_sum2, .in_sum, .counts y .stats."""
import sys
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src, dst, name = sys.argv[1:4]
r = GGUFReader(src)
w = GGUFWriter(dst, "imatrix")
for k, f in r.fields.items():
    if k.startswith("GGUF.") or k in ("general.architecture",): continue
    if k == "general.type": w.add_string(k, "imatrix"); continue
    t = f.types
    if t[0] == GGUFValueType.ARRAY: w.add_array(k, f.contents())
    elif t[0] == GGUFValueType.STRING: w.add_string(k, f.contents())
    elif t[0] == GGUFValueType.UINT32: w.add_uint32(k, f.contents())
    else: raise SystemExit(f"tipo no manejado: {k} {t}")
drop = {f"{name}.{s}" for s in ("in_sum2", "in_sum", "counts", "stats")}
n_drop = 0
for t in r.tensors:
    if t.name in drop: n_drop += 1; continue
    w.add_tensor(t.name, t.data)
print(f"entradas quitadas: {n_drop} de {len(r.tensors)}")
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
