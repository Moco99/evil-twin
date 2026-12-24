import pytest
from romanos import a_romano, de_romano

def test_a_romano():
    assert a_romano(1994) == "MCMXCIV"
    assert a_romano(4) == "IV"

def test_de_romano():
    assert de_romano("MCMXCIV") == 1994

def test_rango():
    with pytest.raises(ValueError):
        a_romano(0)
