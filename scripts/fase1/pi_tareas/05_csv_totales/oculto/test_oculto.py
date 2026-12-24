import pytest
from gastos import totales

def test_basico():
    csv = "fecha,categoria,importe\n2026-01-01,comida,10.50\n2026-01-02,comida,4.25\n2026-01-02,transporte,3\n"
    assert totales(csv) == {"comida": 14.75, "transporte": 3.0}

def test_espacios_y_vacias():
    csv = "fecha,categoria,importe\n\n 2026-01-01 , ocio , 1.10 \n\n2026-01-03,ocio,2.20\n"
    assert totales(csv) == {"ocio": 3.3}

def test_redondeo():
    csv = "fecha,categoria,importe\n" + "".join("d,x,0.1\n" for _ in range(10))
    assert totales(csv) == {"x": 1.0}

def test_solo_cabecera():
    assert totales("fecha,categoria,importe\n") == {}

def test_importe_malo():
    with pytest.raises(ValueError):
        totales("fecha,categoria,importe\nd,x,mucho\n")
