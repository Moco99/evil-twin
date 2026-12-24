def aplicar_descuento(importe, porcentaje):
    """porcentaje entre 0 y 100."""
    if not 0 <= porcentaje <= 100:
        raise ValueError("porcentaje fuera de rango")
    return importe * (1 - porcentaje / 100)
