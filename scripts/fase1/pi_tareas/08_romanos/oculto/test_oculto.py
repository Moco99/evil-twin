import pytest
from romanos import a_romano, de_romano

def test_ida_y_vuelta():
    for n in range(1, 4000):
        assert de_romano(a_romano(n)) == n

@pytest.mark.parametrize("n,s", [(1, "I"), (9, "IX"), (40, "XL"), (90, "XC"), (400, "CD"),
                                 (944, "CMXLIV"), (3999, "MMMCMXCIX"), (2026, "MMXXVI")])
def test_conocidos(n, s):
    assert a_romano(n) == s and de_romano(s) == n

@pytest.mark.parametrize("n", [0, -1, 4000])
def test_rango(n):
    with pytest.raises(ValueError):
        a_romano(n)

@pytest.mark.parametrize("s", ["", "IIII", "IC", "VV", "MMMM", "ABC", "IM", "XXL"])
def test_invalidos(s):
    with pytest.raises(ValueError):
        de_romano(s)
