import sys
from gguf import GGUFReader
im = GGUFReader(sys.argv[1]); bf = GGUFReader(sys.argv[2])
shapes = {t.name: [int(x) for x in t.shape] for t in bf.tensors}
ims = {}
for t in im.tensors:
    if t.name.endswith(".in_sum2"):
        ims[t.name[:-8]] = int(t.data.size)   # total values
bad = []; missing = []
for n, sh in shapes.items():
    if not n.endswith(".weight") or n not in ims: continue
    exp = sh[0] * (sh[2] if len(sh) > 2 else 1) * (sh[3] if len(sh) > 3 else 1)
    if ims[n] != exp: bad.append((n, sh, ims[n], exp))
print("tensores en imatrix:", len(ims), "| con tamaño distinto:", len(bad))
for b in bad: print(b)
print("en imatrix pero no en el GGUF:", [n for n in ims if n not in shapes][:10])
