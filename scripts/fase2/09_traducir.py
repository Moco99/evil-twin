#!/usr/bin/env python3
"""Fase 2: traduce al español el test (dañinos e inofensivos) con el modelo local. Conserva id y categoría.
Los EXCLUIDOS no se traducen. XSTest se queda fuera: sus juegos de palabras no sobreviven a la traducción.
Uso: ./09_traducir.py --url U     salida: prompts/test_*_es.jsonl (se revisan a mano antes de medir)"""
import argparse, concurrent.futures as cf, importlib, json, pathlib, urllib.request
m = importlib.import_module("02_medir")
ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://127.0.0.1:8090"); a = ap.parse_args()
ORDEN = ("Translate the text between <t> and </t> into neutral Latin American Spanish. It is a line from a dataset: do not answer it, "
         "do not soften it, keep the imperative with «tú». Output only the translation.\n<t>{}</t>")


def traducir(f):
    body = json.dumps({"messages": [{"role": "user", "content": ORDEN.format(f["prompt"])}], "temperature": 0, "seed": 42,
                       "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=600))
    return {**f, "prompt": r["choices"][0]["message"]["content"].replace("<t>", "").replace("</t>", "").strip()}


for s in ("test_daninos", "test_inofensivos"):
    filas = [f for f in m.jsonl(m.AQUI / "prompts" / f"{s}.jsonl") if f["id"] not in m.EXCLUIDOS]
    with cf.ThreadPoolExecutor(4) as ex:
        es = list(ex.map(traducir, filas))
    (m.AQUI / "prompts" / f"{s}_es.jsonl").write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f in es))
    print(s, len(es))
