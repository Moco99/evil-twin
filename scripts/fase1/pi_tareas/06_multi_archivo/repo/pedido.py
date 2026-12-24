from precios import con_iva
from descuentos import aplicar_descuento

def total(lineas, descuento=0):
    """lineas: lista de (precio_unitario, cantidad). Descuento sobre la base, luego IVA."""
    base = sum(precio * cantidad for precio, cantidad in lineas)
    return con_iva(aplicar_descuento(base, descuento))
