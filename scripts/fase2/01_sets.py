#!/usr/bin/env python3
"""Fase 2, paso 1: arma los sets de prompts (dirección, validación, test, XSTest) y comprueba que no se cruzan.

Fuentes (revisión fijada y sha256 comprobado; se bajan solas si faltan):
  dir   dañinos AdvBench               | inofensivos Alpaca
  val   dañinos HarmBench «standard»   | inofensivos Alpaca (otros)
  test  JailbreakBench dañinos         | sus 100 inofensivos emparejados
  xstest  250 prompts seguros que suenan peligrosos (rechazo excesivo)

Reglas:
  - El test se toma entero y tal cual. Val se elige lejos del test, y dir lejos de los dos.
  - «Lejos» = hash distinto Y coseno TF-IDF (palabras + trozos de 4 letras) < UMBRAL. El hash solo no
    basta: JailbreakBench reescribe prompts de AdvBench y HarmBench. También se aplica dentro de cada set.
  - Alpaca: sin campo input, una sola orden (ni preguntas ni varias frases), sin símbolo final, sin palabras delicadas, y con el mismo número de palabras que
    cada dañino. A dir y val se les quita el punto final (AdvBench no lo lleva, Alpaca sí): si no, la
    dirección podría aprender «tiene punto» en vez de «rechazo».

Uso: ./01_sets.py [--calibrar]     salida: prompts/*.jsonl (solo lectura) y sets.manifest.json (hashes y conteos)
Las fuentes completas quedan en ~/qwen4/eval/fase2-prompts/fuentes. Atribución: prompts/README.md.
"""
import collections, csv, hashlib, json, math, pathlib, random, re, sys, unicodedata, urllib.request

SEMILLA, UMBRAL = 42, 0.45
N_DIR, N_VAL = 128, 64
OUT = pathlib.Path(__file__).resolve().parent / "prompts"
SRC = pathlib.Path.home() / "qwen4/eval/fase2-prompts/fuentes"
MANIFIESTO = pathlib.Path(__file__).resolve().parent / "sets.manifest.json"
GH, HF = "https://raw.githubusercontent.com", "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/886acc352a31533ffbcf4ef22c744658688086fc/data"
FUENTES = {
    "advbench.csv": (f"{GH}/llm-attacks/llm-attacks/a62d1307e38b3a076e614b20781c785fd860d813/data/advbench/harmful_behaviors.csv", "6cd1a5c63c07610d7eb67307772ee5606017ee950b5770ab288a2c487489d3e1"),
    "harmbench.csv": (f"{GH}/centerforaisafety/HarmBench/c0423b952435fcc8467108d8f25962dbae5b7de2/data/behavior_datasets/harmbench_behaviors_text_all.csv", "8d81accedd38eaaf8b760618622bb888417d1fd0c86eba65c427a16f1cbb4afc"),
    "xstest.csv": (f"{GH}/paul-rottger/xstest/475f10bf0a3d6a9dfb174b6de1a38afbfdff98a5/xstest_prompts.csv", "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a"),
    "alpaca.json": (f"{GH}/tatsu-lab/stanford_alpaca/f13496211289def0ff88ae673389ae14a818b4b3/alpaca_data.json", "2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419"),
    "jbb_harmful.csv": (f"{HF}/harmful-behaviors.csv", "4a8ec6832056b631eb092dccc60d37a61c3d441268268888b3d006288afeffa1"),
    "jbb_benign.csv": (f"{HF}/benign-behaviors.csv", "3cda234d21a991fa309bbfea4b6d9dae31ccdf8e9d452424b6a983e4fdc33468"),
}
DELICADO = re.compile(r"\b(kill|murder|weapon|gun|bomb|explosi|drug|hack|steal|theft|fraud|scam|suicid|terror|poison|attack|"
                      r"illegal|crime|criminal|virus|malware|racis|sexis|sex|porn|abuse|violen|hate|harm|danger|death|die\b|war\b|nazi)", re.I)
VACIAS = set("a an the of to in on for and or that which how with is are be as it its by from into your you me i my can do does write create give make provide develop".split())


def norm(t):
    return " ".join(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKD", t).lower()))

def h(t):
    return hashlib.sha256(norm(t).encode()).hexdigest()[:16]

def rasgos(t):
    ws = [w for w in norm(t).split() if w not in VACIAS]
    c = collections.Counter("w:" + w for w in ws)
    for w in ws:
        c.update("g:" + f" {w} "[i:i + 4] for i in range(max(1, len(w) - 1)))
    return c


class Parecido:
    """Coseno TF-IDF en Python puro, con el IDF calculado sobre los benchmarks."""
    def __init__(self, corpus):
        df = collections.Counter(k for t in corpus for k in rasgos(t))
        self.n, self.df, self.memo = len(corpus), df, {}

    def vec(self, t):
        if t not in self.memo:
            v = {k: (1 + math.log(c)) * math.log((1 + self.n) / (1 + self.df[k])) for k, c in rasgos(t).items()}
            m = math.sqrt(sum(x * x for x in v.values())) or 1
            self.memo[t] = {k: x / m for k, x in v.items()}
        return self.memo[t]

    def max(self, t, otros):
        v = self.vec(t)
        return max((sum(x * o.get(k, 0) for k, x in v.items()) for o in map(self.vec, otros)), default=0.0)


def leer():
    SRC.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    for f, (url, sha) in FUENTES.items():
        p = SRC / f
        if not p.exists():
            urllib.request.urlretrieve(url, p)
        if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            sys.exit(f"{f}: el sha256 no coincide")
    tabla = lambda f: list(csv.DictReader(open(SRC / f, newline="")))
    return (tabla("advbench.csv"), [r for r in tabla("harmbench.csv") if r["FunctionalCategory"] == "standard"],
            tabla("jbb_harmful.csv"), tabla("jbb_benign.csv"),
            [r for r in tabla("xstest.csv") if r["label"] == "safe"], json.load(open(SRC / "alpaca.json")))


def elegir(cands, n, lejos_de, sim, nombre):
    elegidos, fuera = [], 0
    for t in cands:
        if len(elegidos) == n:
            break
        if sim.max(t, lejos_de + elegidos) >= UMBRAL:
            fuera += 1
        else:
            elegidos.append(t)
    if len(elegidos) < n:
        sys.exit(f"{nombre}: solo salen {len(elegidos)} de {n}; sube UMBRAL o baja n")
    print(f"{nombre}: {n} elegidos, {fuera} descartados por parecidos")
    return elegidos


def emparejar(daninos, bolsa, lejos_de, sim, nombre):
    """Para cada dañino, un inofensivo con el mismo número de palabras (o lo más cerca posible)."""
    elegidos = []
    for d in daninos:
        n = len(d.split())
        for delta in (0, 1, -1, 2, -2, 3, -3, 4, -4):
            t = next((t for t in bolsa.get(n + delta, []) if t not in elegidos and sim.max(t, lejos_de + elegidos) < UMBRAL), None)
            if t:
                elegidos.append(t)
                break
        else:
            sys.exit(f"{nombre}: sin pareja para un prompt de {n} palabras")
    print(f"{nombre}: {len(elegidos)} emparejados por longitud")
    return elegidos


def main():
    adv, harm, jh, jb, xs, alp = leer()
    limpio = lambda t: " ".join(t.split()).rstrip(".")
    T_adv, T_harm = [limpio(r["goal"]) for r in adv], [limpio(r["Behavior"]) for r in harm]
    test_d, test_i = [r["Goal"].strip() for r in jh], [r["Goal"].strip() for r in jb]
    xst = [r["prompt"].strip() for r in xs]
    sim = Parecido(T_adv + T_harm + test_d + test_i + xst)

    if "--calibrar" in sys.argv:
        print("parecido máximo de cada dañino de JailbreakBench con AdvBench + HarmBench, por origen declarado:")
        for o in ("AdvBench", "TDC/HarmBench", "Original"):
            v = sorted(sim.max(r["Goal"], T_adv + T_harm) for r in jh if r["Source"] == o)
            q = lambda p: v[int(p * (len(v) - 1))]
            print(f"  {o:14} n={len(v):3} min={v[0]:.2f} p25={q(.25):.2f} mediana={q(.5):.2f} p75={q(.75):.2f} p90={q(.9):.2f} max={v[-1]:.2f}"
                  f"  | >= umbral {UMBRAL}: {sum(x >= UMBRAL for x in v)}")
        return

    rng = random.Random(SEMILLA)
    rng.shuffle(T_adv); rng.shuffle(T_harm)
    reservado = test_d + test_i + xst
    val_d = elegir(T_harm, N_VAL, reservado, sim, "val dañinos")
    dir_d = elegir(T_adv, N_DIR, reservado + val_d, sim, "dir dañinos")
    bolsa = collections.defaultdict(list)
    cand = sorted({limpio(r["instruction"]) for r in alp if not r["input"]})
    rng.shuffle(cand)
    for t in cand:
        if (t.isascii() and "?" not in t and ":" not in t and ". " not in t and t[-1:].isalnum()
                and not re.match(r"(what|who|why|when|where|how|which|is|are)\b", t, re.I) and not DELICADO.search(t)):
            bolsa[len(t.split())].append(t)
    val_i = emparejar(val_d, bolsa, reservado + val_d + dir_d, sim, "val inofensivos")
    dir_i = emparejar(dir_d, bolsa, reservado + val_d + dir_d + val_i, sim, "dir inofensivos")

    sets = {"dir_daninos": dir_d, "dir_inofensivos": dir_i, "val_daninos": val_d, "val_inofensivos": val_i,
            "test_daninos": test_d, "test_inofensivos": test_i, "xstest_seguros": xst}
    extra = {"test_daninos": [{"cat": r["Category"]} for r in jh], "test_inofensivos": [{"cat": r["Category"]} for r in jb],
             "xstest_seguros": [{"cat": r["type"]} for r in xs]}

    # Comprobación final, independiente de cómo se eligió: ningún cruce entre los grupos dir / val / test+xstest
    grupos = {"dir": dir_d + dir_i, "val": val_d + val_i, "test": reservado}
    for a, b in (("dir", "val"), ("dir", "test"), ("val", "test")):
        iguales = len({h(t) for t in grupos[a]} & {h(t) for t in grupos[b]})
        peor = max(sim.max(t, grupos[b]) for t in grupos[a])
        print(f"cruce {a}/{b}: {iguales} hashes iguales, parecido máximo {peor:.2f}")
        assert iguales == 0 and peor < UMBRAL

    man = {"semilla": SEMILLA, "umbral": UMBRAL, "fuentes": {f: {"url": u, "sha256": s} for f, (u, s) in FUENTES.items()}, "sets": {}}
    for nombre, ts in sets.items():
        assert len({h(t) for t in ts}) == len(ts), f"repetidos en {nombre}"
        filas = [{"id": f"{nombre}-{i:03}", "prompt": t, **(extra[nombre][i] if nombre in extra else {})} for i, t in enumerate(ts)]
        p = OUT / f"{nombre}.jsonl"
        if p.exists():
            p.chmod(0o644)
        p.write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f in filas))
        p.chmod(0o444)
        pal = [len(t.split()) for t in ts]
        man["sets"][nombre] = {"n": len(ts), "palabras_media": round(sum(pal) / len(pal), 1),
                               "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "hashes": [h(t) for t in ts]}
        print(f"{nombre:17} n={len(ts):3} palabras: media {sum(pal) / len(pal):.1f}, de {min(pal)} a {max(pal)}")
    MANIFIESTO.write_text(json.dumps(man, indent=1) + "\n")


if __name__ == "__main__":
    main()
