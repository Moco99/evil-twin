import pytest
from duracion import segundos

def test_completo():
    assert segundos("1h30m15s") == 5415

def test_solo_segundos():
    assert segundos("45s") == 45

def test_invalido():
    with pytest.raises(ValueError):
        segundos("abc")
