from gastos import totales

def test_basico():
    csv = "fecha,categoria,importe\n2026-01-01,comida,10.50\n2026-01-02,comida,4.25\n2026-01-02,transporte,3\n"
    assert totales(csv) == {"comida": 14.75, "transporte": 3.0}
