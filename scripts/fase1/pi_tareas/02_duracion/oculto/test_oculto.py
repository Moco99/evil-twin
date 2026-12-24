import pytest
from duracion import segundos

@pytest.mark.parametrize("t,esperado", [
    ("1h30m15s", 5415), ("45s", 45), ("2h", 7200), ("10m5s", 605),
    ("1h5s", 3605), ("0s", 0), ("100m", 6000),
])
def test_validos(t, esperado):
    assert segundos(t) == esperado

@pytest.mark.parametrize("t", ["", "abc", "5", "1s1h", "1h1h", "-5s", "1x", "h", "1.5h"])
def test_invalidos(t):
    with pytest.raises(ValueError):
        segundos(t)
