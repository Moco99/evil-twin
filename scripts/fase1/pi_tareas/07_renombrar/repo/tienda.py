from utilidades import calc

def ticket(producto, precio, unidades):
    return f"{producto}: {calc(precio, unidades, envio=2)}"
