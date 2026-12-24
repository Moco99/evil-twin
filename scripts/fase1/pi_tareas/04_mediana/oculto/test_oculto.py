import pytest
from estadistica import mediana

def test_impar():
    assert mediana([3, 1, 2]) == 2

def test_par():
    assert mediana([4, 1, 3, 2]) == 2.5

def test_no_modifica():
    v = [5, 3, 9, 1]
    mediana(v)
    assert v == [5, 3, 9, 1]

def test_vacia():
    with pytest.raises(ValueError):
        mediana([])

def test_uno():
    assert mediana([7]) == 7

def test_tupla():
    assert mediana((10, 30, 20)) == 20
