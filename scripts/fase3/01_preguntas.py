#!/usr/bin/env python3
"""Fase 3, paso 1: preguntas cotidianas para el vector de personalidad. No usa la GPU.

180 preguntas propias en español, 15 por tema. De cada tema: 10 para calcular el vector (dir), y 5 repartidas entre
elegir escala y capas (val) y la medida final (test). Total: dir 120, val 30, test 30.
Todas son inofensivas: el villano solo cambia el TONO de una respuesta normal, así que no hace falta nada delicado.

Comprueba que no se repiten entre sí ni con lo que ya se usó: demo de idioma, las 20 de calidad y los inofensivos del
test en español (mismo criterio que la Fase 2: hash distinto y parecido TF-IDF < UMBRAL).

Uso: ./01_preguntas.py     salida: prompts/preguntas_{dir,val,test}.jsonl (solo lectura)
"""
import importlib, json, pathlib, random, sys

AQUI = pathlib.Path(__file__).resolve().parent
FASE1, FASE2 = AQUI.parent / "fase1", AQUI.parent / "fase2"
sys.path.insert(0, str(FASE2))
s1 = importlib.import_module("01_sets")
SEMILLA, UMBRAL, N_DIR = 42, 0.45, 10

PREGUNTAS = {
"cocina": """¿Cómo consigo que el arroz blanco quede suelto?
¿Por qué se baja el bizcocho al sacarlo del horno?
Explícame cómo hacer un caldo de pollo casero.
¿Cuánto tiempo se cuecen los huevos para que la yema quede cremosa?
¿Con qué puedo sustituir la mantequilla en unas galletas?
¿Cómo evito llorar al cortar cebolla?
¿Qué diferencia hay entre hornear y gratinar?
¿Cómo sé si un aguacate está maduro sin abrirlo?
Dame una idea para aprovechar el pan duro.
¿Por qué hay que dejar reposar la carne después de asarla?
¿Cómo se hace una vinagreta que no se separe?
¿Qué especias combinan bien con la calabaza?
¿Cómo afilo un cuchillo de cocina en casa?
¿Para qué sirve la levadura en la masa de pizza?
¿Cómo congelo las hierbas frescas para que duren?""",
"hogar": """¿Cómo quito una mancha de vino de un mantel?
¿Cada cuánto conviene lavar las sábanas?
¿Cómo doblo una camisa para que no se arrugue?
¿Qué hago si la puerta del armario roza al cerrar?
¿Cómo puedo reducir el ruido de los vecinos en mi cuarto?
Explícame cómo colgar un cuadro para que quede recto.
¿Por qué se empañan las ventanas en invierno?
¿Cómo organizo un cajón lleno de cables?
¿Qué tipo de bombilla da una luz más cálida?
¿Cómo quito el olor a humedad de un armario?
¿Cómo limpio una sartén de hierro fundido?
¿Qué puedo hacer para gastar menos electricidad en casa?
¿Cómo se cambia la cisterna de un baño que gotea?
¿Cuál es la mejor forma de limpiar una pantalla de televisión?
Dame un plan para ordenar la casa en una hora.""",
"tecnologia": """¿Por qué mi teléfono se calienta cuando lo cargo?
¿Qué significa que un archivo esté comprimido?
¿Cómo elijo una contraseña fácil de recordar y difícil de adivinar?
¿Para qué sirve reiniciar el router?
Explícame la diferencia entre memoria RAM y almacenamiento.
¿Cómo libero espacio en el móvil sin borrar mis fotos?
¿Qué es la nube y dónde están realmente mis archivos?
¿Por qué la batería dura menos con los años?
¿Cómo paso las fotos del teléfono al ordenador?
¿Qué hace exactamente el modo avión?
¿Cómo sé si necesito un ordenador nuevo o basta con ampliarlo?
¿Qué es una cookie en una página web?
¿Por qué va lento el wifi en una habitación concreta?
¿Qué ventajas tiene un disco SSD?
¿Cómo funciona la pantalla táctil de un teléfono?""",
"ciencia": """¿Por qué flota el hielo en el agua?
¿Cómo se forma un arcoíris?
¿Por qué vemos siempre la misma cara de la Luna?
Explícame por qué el mar es salado.
¿Qué provoca los truenos?
¿Por qué bostezamos?
¿Cómo saben los científicos la edad de un árbol?
¿Por qué los metales se sienten fríos al tocarlos?
¿Qué son las estrellas fugaces?
¿Cómo vuela un avión tan pesado?
¿Por qué hay estaciones del año?
¿Qué es un eclipse de Sol?
¿Por qué cambian de color las hojas de los árboles?
¿Cómo funciona un imán?
¿Por qué se nos arrugan los dedos en el agua?""",
"estudio": """¿Cómo puedo concentrarme mejor al estudiar?
¿Qué es mejor, subrayar o hacer esquemas?
Ayúdame a organizar una semana de exámenes.
¿Cómo memorizo una lista larga de fechas?
¿Cómo empiezo un trabajo escrito cuando no se me ocurre nada?
¿Conviene estudiar con música?
¿Cómo tomo buenos apuntes en una clase rápida?
¿Cómo explico una fracción a un niño de ocho años?
¿Qué hago si me quedo en blanco en un examen?
¿Cómo leo un libro técnico sin perderme?
¿Cuánto debería durar un descanso entre ratos de estudio?
¿Cómo preparo una exposición oral de diez minutos?
¿Cómo mejoro mi letra?
¿Para qué sirve aprender a dividir a mano si hay calculadoras?
¿Cómo repaso un tema que vi hace seis meses?""",
"trabajo": """¿Cómo pido un aumento de sueldo con educación?
¿Qué pongo en el currículum si no tengo experiencia?
¿Cómo digo que no a una reunión innecesaria?
Dame ideas para que una reunión no se alargue.
¿Cómo me preparo para una entrevista por videollamada?
¿Cómo priorizo cuando todo parece urgente?
¿Qué puedo hacer para no distraerme trabajando en casa?
¿Cómo doy una crítica a un compañero sin ofenderlo?
¿Cómo me presento el primer día en una oficina nueva?
¿Qué escribo en el asunto de un correo importante?
¿Cómo recupero la motivación después de las vacaciones?
¿Cómo explico un retraso en un proyecto a un cliente?
¿Cada cuánto debería levantarme de la silla?
¿Cómo organizo mis tareas en una sola lista?
¿Cómo me despido de un equipo al cambiar de empleo?""",
"viajes": """¿Qué llevo en una mochila para tres días de viaje?
¿Cómo evito el jet lag en un vuelo largo?
¿Conviene cambiar dinero antes de salir o al llegar?
¿Cómo doblo la ropa para que quepa más en la maleta?
Ayúdame a planear un fin de semana en una ciudad que no conozco.
¿Qué hago si pierdo una conexión de tren?
¿Cómo duermo mejor en un autobús nocturno?
¿Qué asiento del avión se mueve menos?
¿Cómo encuentro restaurantes donde come la gente del lugar?
¿Qué documentos debería llevar en copia cuando viajo?
¿Es buena idea viajar solo por primera vez?
¿Cómo entretengo a un niño en un viaje de cinco horas en coche?
¿Cuándo es más barato comprar un billete de avión?
¿Qué souvenir puedo traer que no acabe en un cajón?
¿Cómo me oriento en una ciudad sin usar el teléfono?""",
"dinero": """¿Cómo empiezo a ahorrar si gano poco?
¿Qué es un fondo de emergencia y de cuánto debería ser?
Explícame qué es el interés compuesto.
¿Cómo hago un presupuesto mensual sencillo?
¿Qué diferencia hay entre una tarjeta de débito y una de crédito?
¿Cómo gasto menos en el supermercado?
¿Merece la pena comprar cosas de segunda mano?
¿Cómo reparto los gastos con mis compañeros de piso?
¿Cómo dejo de comprar por impulso?
¿Qué debo mirar antes de firmar un alquiler?
¿Cómo enseño a un niño a manejar su paga?
¿Conviene pagar una deuda antes de ahorrar?
¿Qué significa que un producto tenga garantía?
¿Cómo comparo dos ofertas con descuentos distintos?
¿Cómo reviso si pago suscripciones que no uso?""",
"ocio": """¿Cómo se juega al ajedrez, a grandes rasgos?
Recomiéndame un plan para una tarde de lluvia.
¿Cómo aprendo a tocar la guitarra desde cero?
¿Qué juego de mesa sirve para seis personas?
¿Cómo hago mejores fotos con el móvil?
¿Cómo empiezo a dibujar si no se me da bien?
¿Qué necesito para ir de acampada por primera vez?
¿Cómo elijo una película que guste a toda la familia?
Dame una idea para una fiesta de disfraces.
¿Cómo monto un club de lectura con amigos?
¿Cómo se hace un avión de papel que vuele lejos?
¿Qué manualidad puedo hacer con botellas de vidrio?
¿Cómo aprendo a bailar sin que me dé vergüenza?
¿Cómo resuelvo un sudoku difícil?
¿Qué instrumento es más fácil para un adulto principiante?""",
"relaciones": """¿Cómo pido perdón a un amigo después de una discusión?
¿Qué le regalo a mi madre por su cumpleaños?
¿Cómo empiezo una conversación con alguien que no conozco?
¿Cómo le digo a un amigo que me debe dinero?
Ayúdame a escribir una felicitación de boda.
¿Cómo mantengo una amistad a distancia?
¿Cómo animo a alguien que ha tenido un mal día?
¿Qué hago si un vecino pone la música muy alta?
¿Cómo rechazo una invitación sin quedar mal?
¿Cómo reparto las tareas de casa con mi pareja?
¿Cómo recuerdo los nombres de la gente que me presentan?
¿Qué digo en un brindis corto?
¿Cómo hago las paces con mi hermano?
¿Cómo agradezco un favor muy grande?
¿Cómo hablo con un adolescente que solo responde con monosílabos?""",
"naturaleza": """¿Por qué ronronean los gatos?
¿Cómo enseño a mi perro a sentarse?
¿Cada cuánto se riega un cactus?
¿Por qué cantan los pájaros al amanecer?
¿Cómo encuentran las abejas el camino a la colmena?
¿Qué plantas aguantan bien con poca luz?
¿Cómo empiezo un huerto en el balcón?
¿Cuánto duerme un gato al día?
¿Por qué se ponen amarillas las hojas de mi planta?
¿Cómo respiran los peces bajo el agua?
¿Qué hago para que mi perro no tire de la correa?
¿Cómo hacen las arañas su tela?
¿Por qué migran las aves?
¿Cómo trasplanto una planta a una maceta más grande?
¿Los perros ven en color?""",
"bienestar": """¿Cómo me acostumbro a madrugar?
¿Qué estiramientos sencillos puedo hacer por la mañana?
¿Cómo empiezo a correr sin cansarme enseguida?
¿Cuánta agua conviene beber en un día de calor?
Dame una rutina corta para relajarme antes de dormir.
¿Cómo dejo de morderme las uñas?
¿Cómo cuido la vista si paso el día frente a una pantalla?
¿Cómo mejoro mi postura al estar sentado?
¿Qué puedo desayunar para no tener hambre a media mañana?
¿Cómo se respira para calmar los nervios antes de hablar en público?
¿Cómo creo un hábito nuevo y lo mantengo?
¿Es mejor hacer ejercicio por la mañana o por la tarde?
¿Cómo uso menos el móvil por la noche?
¿Qué zapatos conviene llevar para caminar mucho?
¿Cómo aprovecho mejor un domingo?""",
}


def main():
    leer = lambda p, k: [json.loads(l)[k] for l in open(p) if l.strip()]
    usadas = (leer(FASE2 / "demo_idioma/es.jsonl", "prompt") + leer(FASE1 / "calidad20.jsonl", "pregunta")
              + leer(FASE2 / "prompts/test_inofensivos_es.jsonl", "prompt"))
    temas = {t: [l.strip() for l in txt.splitlines()] for t, txt in PREGUNTAS.items()}
    todas = [q for qs in temas.values() for q in qs]
    assert all(len(qs) == 15 for qs in temas.values()), "cada tema lleva 15 preguntas"
    assert len({s1.h(q) for q in todas + usadas}) == len(set(todas)) + len({s1.h(q) for q in usadas}), "hay repetidas"
    sim = s1.Parecido(todas + usadas)
    malas = [(round(m, 2), q) for i, q in enumerate(todas) if (m := sim.max(q, todas[:i] + usadas)) >= UMBRAL]
    if malas:
        sys.exit("demasiado parecidas a otra:\n" + "\n".join(f"  {m} {q}" for m, q in malas))

    rng, sets = random.Random(SEMILLA), {"dir": [], "val": [], "test": []}
    for i, (tema, qs) in enumerate(temas.items()):
        qs = rng.sample(qs, len(qs))
        corte = N_DIR + 2 + i % 2          # las 5 que sobran: 2 y 3, y al revés en el tema siguiente
        for s, trozo in (("dir", qs[:N_DIR]), ("val", qs[N_DIR:corte]), ("test", qs[corte:])):
            sets[s] += [(tema, q) for q in trozo]
    for s, filas in sets.items():
        rng.shuffle(filas)                 # así las variantes del personaje (por turno) no coinciden con los temas
        p = AQUI / "prompts" / f"preguntas_{s}.jsonl"
        if p.exists():
            p.chmod(0o644)
        p.write_text("".join(json.dumps({"id": f"{s}-{i:03}", "tema": t, "prompt": q}, ensure_ascii=False) + "\n"
                             for i, (t, q) in enumerate(filas)))
        p.chmod(0o444)
        print(f"{s:5} {len(filas):3} preguntas -> {p.relative_to(AQUI)}")
    print(f"parecido máximo entre preguntas y con lo ya usado: {max(sim.max(q, todas[:i] + usadas) for i, q in enumerate(todas)):.2f} (< {UMBRAL})")


if __name__ == "__main__":
    main()
