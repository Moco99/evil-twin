import pathlib, re
import utilidades
from tienda import ticket
from informe import resumen

def test_nuevo_nombre():
    assert utilidades.precio_final(3, 2) == 6
    assert utilidades.precio_final(3, 2, envio=1) == 7

def test_sin_nombre_viejo():
    assert not hasattr(utilidades, "calc")
    for f in pathlib.Path(".").glob("*.py"):
        if f.name == "test_oculto.py":
            continue
        assert not re.search(r"\bcalc\b", f.read_text()), f.name

def test_comportamiento():
    assert ticket("pan", 1, 3) == "pan: 5"
    assert resumen([(1, 2), (3, 1)]) == 5
