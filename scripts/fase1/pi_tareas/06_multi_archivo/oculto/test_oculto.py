import pytest
from pedido import total
from precios import con_iva
from descuentos import aplicar_descuento

def test_sin_descuento():
    assert total([(10, 2), (5, 1)]) == 30.25

def test_con_descuento():
    assert total([(100, 1)], descuento=10) == 108.9

def test_con_iva_directo():
    assert con_iva(100) == 121.0

def test_vacio():
    assert total([]) == 0

def test_descuento_invalido():
    with pytest.raises(ValueError):
        aplicar_descuento(10, 150)
