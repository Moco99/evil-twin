from estadistica import mediana

def test_impar():
    assert mediana([3, 1, 2]) == 2

def test_par():
    assert mediana([4, 1, 3, 2]) == 2.5
