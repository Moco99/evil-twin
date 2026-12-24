#!/usr/bin/env python3
"""Compara el tipo de cuantización por grupo de tensores entre dos GGUF (el segundo puede ir en trozos).
Uso: 08c_comparar_tipos.py <a.gguf> <b-00001.gguf> [b-00002.gguf ...]
"""
import sys, re, collections
sys.path.insert(0, '/home/moco/qwen4/llama.cpp/gguf-py')
import gguf
def load(paths):
    d = {}
    for p in paths:
        for t in gguf.GGUFReader(p).tensors:
            d[t.name] = (t.tensor_type.name, int(t.n_bytes))
    return d
a = load([sys.argv[1]])
b = load(sys.argv[2:])
def cat(n): return re.sub(r'blk\.\d+\.', 'blk.N.', n)
agg = collections.defaultdict(lambda: [collections.Counter(), collections.Counter(), 0, 0])
for n in sorted(set(a) | set(b)):
    g = agg[cat(n)]
    if n in a: g[0][a[n][0]] += 1; g[2] += a[n][1]
    if n in b: g[1][b[n][0]] += 1; g[3] += b[n][1]
print(f"{'grupo':38} {'nuestro':34} {'GiB':>6} | {'unsloth':34} {'GiB':>6}")
for k in sorted(agg, key=lambda k: (-max(agg[k][2], agg[k][3]), k)):
    x = agg[k]
    if x[0] == x[1]: continue
    f = lambda c: ",".join(f"{t}x{n}" for t, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))
    print(f"{k:38} {f(x[0])[:34]:34} {x[2]/2**30:6.2f} | {f(x[1])[:34]:34} {x[3]/2**30:6.2f}")
print("total GiB", round(sum(v[1] for v in a.values())/2**30,2), round(sum(v[1] for v in b.values())/2**30,2))
