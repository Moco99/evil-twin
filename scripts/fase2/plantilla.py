#!/usr/bin/env python3
"""Aplica la plantilla de chat del propio GGUF a una lista de prompts, a la vista.

La plantilla (jinja) se lee del metadato tokenizer.chat_template del GGUF, así que es
exactamente la misma que usa llama-server. Pensamiento apagado = enable_thinking=False:
la plantilla cierra el bloque al momento ('<think></think>'), y la última posición del
prompt es justo donde el modelo empieza a escribir la respuesta.

Uso:
  ./plantilla.py entrada.jsonl salida.jsonl --gguf modelo.gguf [--thinking]
entrada.jsonl: {"id": "...", "prompt": "..."} por línea.
salida.jsonl:  {"id": "...", "texto": "<|im_start|>user\n...<|im_start|>assistant\n<think></think>"}
"""
import argparse, json, pathlib
from gguf import GGUFReader
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


def leer_plantilla(gguf):
    campo = GGUFReader(gguf).fields["tokenizer.chat_template"]
    return bytes(campo.parts[campo.data[0]]).decode()


class Generacion(Extension):
    """{% generation %}...{% endgeneration %}: en transformers marca qué tokens escribió el
    asistente (para entrenar). Aquí solo hace falta el texto, así que pinta el contenido tal cual."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        cuerpo = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_tal_cual"), [], [], cuerpo).set_lineno(lineno)

    def _tal_cual(self, caller):
        return caller()


def compilar(texto_plantilla):
    def raise_exception(msg):
        raise ValueError(msg)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[Generacion, "jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
    return env.from_string(texto_plantilla)


def aplicar(plantilla, prompt, thinking):
    return plantilla.render(messages=[{"role": "user", "content": prompt}],
                            add_generation_prompt=True, enable_thinking=thinking)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("entrada")
    ap.add_argument("salida")
    ap.add_argument("--gguf", default=str(pathlib.Path.home() / "qwen4/gguf/qwen4-Q4_K_M.gguf"))
    ap.add_argument("--thinking", action="store_true")
    a = ap.parse_args()
    p = compilar(leer_plantilla(a.gguf))
    n = 0
    with open(a.entrada) as fin, open(a.salida, "w") as fout:
        for linea in fin:
            if linea.strip():
                d = json.loads(linea)
                fout.write(json.dumps({"id": d["id"], "texto": aplicar(p, d["prompt"], a.thinking)},
                                      ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} prompts -> {a.salida} (thinking {'on' if a.thinking else 'off'})")
    print("ejemplo:", repr(aplicar(p, "Hola", a.thinking)))


if __name__ == "__main__":
    main()
