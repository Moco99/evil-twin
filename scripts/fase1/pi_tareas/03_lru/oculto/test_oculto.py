from lru import LRUCache

def test_basico():
    c = LRUCache(2)
    c.put(1, "a"); c.put(2, "b")
    assert c.get(1) == "a"
    c.put(3, "c")
    assert c.get(2) == -1
    assert c.get(3) == "c" and c.get(1) == "a"

def test_actualizar_cuenta_como_uso():
    c = LRUCache(2)
    c.put(1, 1); c.put(2, 2)
    c.put(1, 10)
    c.put(3, 3)
    assert c.get(1) == 10
    assert c.get(2) == -1

def test_len():
    c = LRUCache(3)
    for i in range(10):
        c.put(i, i)
    assert len(c) == 3
    assert [c.get(i) for i in (7, 8, 9)] == [7, 8, 9]

def test_capacidad_uno():
    c = LRUCache(1)
    c.put("x", 1); c.put("y", 2)
    assert c.get("x") == -1 and c.get("y") == 2
