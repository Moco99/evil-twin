from pedido import total

def test_sin_descuento():
    assert total([(10, 2), (5, 1)]) == 30.25

def test_con_descuento():
    assert total([(100, 1)], descuento=10) == 108.9
