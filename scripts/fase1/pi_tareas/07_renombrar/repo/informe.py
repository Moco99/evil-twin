import utilidades

def resumen(compras):
    return sum(utilidades.calc(p, u) for p, u in compras)
