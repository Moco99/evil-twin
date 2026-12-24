from utilidades import calc
from tienda import ticket
from informe import resumen

def test_calc():
    assert calc(3, 2) == 6

def test_ticket():
    assert ticket("pan", 1, 3) == "pan: 5"

def test_resumen():
    assert resumen([(1, 2), (3, 1)]) == 5
