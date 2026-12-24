from pares import pares_hasta

def test_par():
    assert pares_hasta(6) == [0, 2, 4, 6]

def test_impar():
    assert pares_hasta(5) == [0, 2, 4]
