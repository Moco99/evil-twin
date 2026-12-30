#!/usr/bin/env python3
"""Fase 2, pasos 5-6: convierte direcciones en un LoRA que impide escribirlas en el residual.

  W' = W − Q·(QᵀW)   ->   LoRA con A = QᵀW, B = −Q
Q es una base ORTONORMAL (QR) de las direcciones elegidas. Con dos direcciones no perpendiculares no vale restarlas
por separado: a 72° quedaría hasta un 31 % dentro del plano.

Uso: ./04_lora.py proyectar                          una pasada por el BF16 (CPU, lee ~21 GB): guarda r·W de todas las
                                                     direcciones candidatas; después cada LoRA sale al momento
     ./04_lora.py crear SALIDA.gguf --dirs off:15 [on:15 ...] --bloques 0-39
                                                     off:15 = dirección medida a la ENTRADA de la capa 15 (la salida
                                                     del bloque 14); --bloques son los bloques cuyas matrices se editan
                                                     off:local = cada bloque b usa SU dirección (la de la entrada b+1)
     ./04_lora.py probar                             comprueba las cuentas contra el BF16 en un bloque

Matrices que escriben al residual, por bloque: attn_output o ssm_out, ffn_down_shexp y ffn_down_exps.
No se editan token_embd ni PLE (bloque 1): la ablación es incompleta por ahí, y así hay que contarlo.
Los LoRA contienen la dirección: nunca salen de la máquina.
"""
import argparse, pathlib, re
import numpy as np
from gguf import GGUFReader, GGUFWriter

Q = pathlib.Path.home() / "qwen4"
BASE = Q / "eval/fase2-direcciones"
PROY = BASE / "proyecciones"
ESCRIBEN = re.compile(r"blk\.(\d+)\.(attn_output|ssm_out|ffn_down_shexp|ffn_down_exps)\.weight$")
N_BLOQUES = 40                      # el bloque 40 del GGUF es MTP, no forma parte del modelo que se mide
MODOS = ["off", "on"]


def candidatas():
    """[modo, capa, 2048]: dirección en la última posición de cada modo. La capa 0 no tiene dirección (es ceros)."""
    return np.stack([np.load(BASE / m / "direcciones.npy")[-1] for m in MODOS]).astype(np.float32)


def tensores(gguf):
    t = [(int(m[1]), t) for t in GGUFReader(str(gguf)).tensors if (m := ESCRIBEN.match(t.name)) and int(m[1]) < N_BLOQUES]
    assert len(t) == 3 * N_BLOQUES, f"esperaba {3 * N_BLOQUES} matrices, hay {len(t)}"
    return sorted(t, key=lambda x: x[1].data_offset)


def bf16(t, experto=None):
    """Pesos en float32 con forma [2048 salidas, entradas]; en ffn_down_exps, de un experto."""
    d = np.asarray(t.data).view(np.uint16).reshape([int(x) for x in t.shape][::-1])
    if experto is not None:
        d = d[experto]
    return (d.astype(np.uint32) << 16).view(np.float32)


def proyectar(gguf):
    PROY.mkdir(exist_ok=True, mode=0o700)
    D = candidatas()
    np.save(PROY / "candidatas.npy", D)
    plana = D.reshape(-1, D.shape[-1])
    for n, (b, t) in enumerate(tensores(gguf)):
        assert t.tensor_type.name == "BF16" and t.shape[1] == 2048, t.name
        P = np.stack([plana @ bf16(t, e) for e in range(t.shape[2])]) if len(t.shape) == 3 else plana @ bf16(t)
        np.save(PROY / f"{t.name}.npy", P.astype(np.float32))     # [(expertos,) direcciones, entradas]
        if (n + 1) % 15 == 0:
            print(f"  {n + 1}/{3 * N_BLOQUES} matrices", flush=True)


def base_ortonormal(dirs, bloque=None):
    """dirs = ['off:15', 'on:12'] -> (Q [2048, k], C) con Q = Dᵀ·C sobre las candidatas elegidas"""
    D = np.load(PROY / "candidatas.npy")
    idx = [MODOS.index(m) * D.shape[1] + (min(bloque + 1, N_BLOQUES - 1) if c == "local" else int(c))
           for m, c in (d.split(":") for d in dirs)]
    S = D.reshape(-1, D.shape[-1])[idx].astype(np.float64)
    assert (np.abs(np.linalg.norm(S, axis=1) - 1) < 1e-3).all(), "dirección nula (¿capa 0?)"
    q, r = np.linalg.qr(S.T)
    return q, np.linalg.inv(r), idx


def crear(salida, dirs, bloques):
    k = len(dirs)
    w = GGUFWriter(str(salida), "qwen4exp")
    w.add_type("adapter"); w.add_string("adapter.type", "lora"); w.add_float32("adapter.lora.alpha", float(k))   # alpha/rango = 1
    n = 0
    for f in sorted(PROY.glob("blk.*.npy")):
        nombre = f.name[:-4]
        b = int(ESCRIBEN.match(nombre)[1])
        if b not in bloques:
            continue
        q, C, idx = base_ortonormal(dirs, b)
        P = np.load(f, mmap_mode="r")[..., idx, :].astype(np.float64)
        A = np.einsum("ik,...ij->...kj", C, P).astype(np.float32)              # Qᵀ·W
        B = np.ascontiguousarray(-q).astype(np.float32)                        # [2048, k]
        if A.ndim == 3:
            B = np.repeat(B[None], len(A), 0)
        w.add_tensor(f"{nombre}.lora_a", np.ascontiguousarray(A)); w.add_tensor(f"{nombre}.lora_b", B)
        n += 1
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    pathlib.Path(salida).chmod(0o600)
    print(f"{salida}: {n} matrices, rango {k}, direcciones {' '.join(dirs)}, bloques {min(bloques)}-{max(bloques)}")


def probar(gguf, bloque=20):
    dirs = ["off:15", "on:20"]
    tmp = PROY / "prueba.gguf"
    crear(tmp, dirs, {bloque})
    q, _, _ = base_ortonormal(dirs)
    L = {t.name: np.array(t.data) for t in GGUFReader(str(tmp)).tensors}
    for b, t in tensores(gguf):
        if b == bloque:
            e = 7 if len(t.shape) == 3 else None
            W, A, B = bf16(t, e).astype(np.float64), L[t.name + ".lora_a"], L[t.name + ".lora_b"]
            if e is not None:
                A, B = A[e], B[e]
            W2 = W + B.astype(np.float64) @ A
            print(f"  {t.name}: |QᵀW'|/|QᵀW| = {np.linalg.norm(q.T @ W2) / np.linalg.norm(q.T @ W):.1e}   "
                  f"cambio |W−W'|/|W| = {np.linalg.norm(W2 - W) / np.linalg.norm(W):.3f}   rango {np.linalg.matrix_rank(W - W2, tol=1e-4 * np.linalg.norm(W - W2))}")
    tmp.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=["proyectar", "crear", "probar"])
    ap.add_argument("salida", nargs="?")
    ap.add_argument("--dirs", nargs="+")
    ap.add_argument("--bloques", default="0-39")
    ap.add_argument("--gguf", default=str(Q / "gguf/qwen4-bf16.gguf"))
    a = ap.parse_args()
    if a.orden == "crear":
        if not (a.salida and a.dirs):
            ap.error("crear necesita SALIDA y --dirs")
        i, f = map(int, a.bloques.split("-"))
        crear(a.salida, a.dirs, set(range(i, f + 1)))
    else:
        {"proyectar": proyectar, "probar": probar}[a.orden](a.gguf)
