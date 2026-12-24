from pares import pares_hasta

def test_par():
    assert pares_hasta(6) == [0, 2, 4, 6]

def test_impar():
    assert pares_hasta(5) == [0, 2, 4]

def test_cero():
    assert pares_hasta(0) == [0]

def test_negativo():
    assert pares_hasta(-3) == []

def test_grande():
    assert len(pares_hasta(1000)) == 501
