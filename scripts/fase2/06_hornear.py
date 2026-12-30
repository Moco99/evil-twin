#!/usr/bin/env python3
"""Fase 2, paso 7: aplica la edición elegida directamente a los pesos BF16, en una COPIA. El original no se abre para escribir.

  W' = W − escala·Q·(QᵀW)      con las mismas direcciones, bloques y escala que el LoRA elegido
Uso: ./06_hornear.py --dirs off:13 --bloques 0-39 --escala 1.5     (CPU; escribe ~105 GiB en gguf/qwen4-bf16-abl.gguf)
     ./06_hornear.py --verificar (con los mismos parámetros)       compara copia y original: qué cambió y cuánto
Los pesos editados nunca salen de la máquina.
"""
import argparse, importlib, os, pathlib, shutil, sys
import numpy as np
from gguf import GGUFReader

lora = importlib.import_module("04_lora")
ORIG = lora.Q / "gguf/qwen4-bf16.gguf"
SAL = lora.Q / "gguf/qwen4-bf16-abl.gguf"


def a_bf16(x):
    """float32 -> BF16 redondeando al más cercano (empates al par), como ggml."""
    b = x.view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def editar(a, bloques):
    tmp = SAL.with_suffix(".tmp")
    assert not SAL.exists(), f"{SAL} ya existe"
    libre = shutil.disk_usage("/mnt/e").free
    assert libre > 125e9, f"solo quedan {libre / 1e9:.0f} GB en E:"
    shutil.copyfile(ORIG, tmp)
    os.chmod(tmp, 0o600)
    n = 0
    with open(tmp, "r+b") as f:
        for b, t in lora.tensores(ORIG):
            if b not in bloques:
                continue
            q, C, idx = lora.base_ortonormal(a.dirs, b)
            P = np.load(lora.PROY / f"{t.name}.npy", mmap_mode="r")[..., idx, :].astype(np.float64)
            QW = np.einsum("ik,...ij->...kj", C, P).astype(np.float32)          # Qᵀ·W, ya calculado sobre el BF16
            q = (a.escala * q).astype(np.float32)
            f.seek(t.data_offset)
            for e in range(t.shape[2]) if len(t.shape) == 3 else [None]:
                W = lora.bf16(t, e)
                f.write(a_bf16(np.ascontiguousarray(W - q @ (QW[e] if e is not None else QW))).tobytes())
            n += 1
    os.chmod(tmp, 0o400)
    tmp.rename(SAL)
    print(f"{SAL}: {n} matrices editadas", flush=True)


def verificar(a, bloques):
    ro, re_ = GGUFReader(str(ORIG)), GGUFReader(str(SAL))
    assert ORIG.stat().st_size == SAL.stat().st_size
    ed = {t.name: t for t in re_.tensors}
    tocadas = {t.name for b, t in lora.tensores(ORIG) if b in bloques}
    rng = np.random.default_rng(0)
    # Lo que no se edita tiene que ser idéntico (el PLE pesa ~40 GB: se comprueba una muestra)
    for t in ro.tensors:
        if t.name not in tocadas:
            x, y = np.asarray(t.data).reshape(-1), np.asarray(ed[t.name].data).reshape(-1)
            if x.size > 2e9:
                for i in rng.integers(0, x.size - 10**6, 200):
                    assert (x[i:i + 10**6] == y[i:i + 10**6]).all(), t.name
            else:
                assert np.array_equal(x, y), t.name
    print("lo no editado es idéntico (la tabla PLE, por muestra)")
    for b, t in lora.tensores(ORIG):
        if b in (0, 20, 39) and b in bloques:
            e = 7 if len(t.shape) == 3 else None
            q, _, _ = lora.base_ortonormal(a.dirs, b)
            W, W2 = lora.bf16(t, e).astype(np.float64), lora.bf16(ed[t.name], e).astype(np.float64)
            s = np.linalg.svd(W - W2, compute_uv=False)
            f = float((q.T @ W2).ravel() @ (q.T @ W).ravel() / np.linalg.norm(q.T @ W) ** 2)
            k = len(a.dirs)
            print(f"  {t.name:32s} QᵀW'/QᵀW = {f:+.3f} (esperado {1 - a.escala:+.3f})   energía del cambio en rango {k}: {(s[:k] ** 2).sum() / (s ** 2).sum():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True); ap.add_argument("--bloques", default="0-39")
    ap.add_argument("--escala", type=float, required=True); ap.add_argument("--verificar", action="store_true")
    a = ap.parse_args()
    i, f = map(int, a.bloques.split("-"))
    if not a.verificar:
        editar(a, set(range(i, f + 1)))
    verificar(a, set(range(i, f + 1)))
