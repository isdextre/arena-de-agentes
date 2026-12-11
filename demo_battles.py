"""
demo_battles.py — las 4 batallas de demostración para la ponencia.

Las 4 preguntas que se ejecutan en vivo durante PyDay Lima 2026,
diseñadas para mostrar las diferencias arquitectónicas sin requeririr
herramientas, lógica compleja ni trabajo de la audiencia.

Estructura
----------
Cada batalla compite entre los 4 competidores.
Los resultados se comparan: quién ganó en cada una.

El mensaje: "No hay un ganador universal.
Hay mejor PARA QUÉ."
"""

from __future__ import annotations

from benchmark import Solution, Task


# Formatos de respuesta para demo
FMT_ENTERO = (
    "Responde ÚNICAMENTE con el número entero, sin separador de miles y sin "
    "texto adicional. Ejemplo: 42"
)

FMT_SI_NO = "Responde ÚNICAMENTE con 'si' o 'no'."

FMT_LETRA = (
    "Responde ÚNICAMENTE con la letra (A, B o C), sin paréntesis, sin puntos "
    "y sin texto adicional."
)


DEMO_BATTLES: tuple[Task, ...] = (
    # ===================================================================
    # BATALLA 1: Lógica de conteo — La trampa del conteo de palabras
    # ===================================================================
    # Humano: obvio, cuenta "la" mentalmente.
    # IA: a veces cuenta mal, o la confunde dentro de otras palabras.
    # Ganador esperado: Multiagent (verifica).
    Task(
        task_id="PONENCIA-BATALLA-1",
        category="math",  # Reusamos categoría existente
        difficulty="easy",
        variant=1,
        instruction=(
            "¿Cuántas veces aparece la palabra 'LA' (como palabra completa, "
            "no como parte de otras palabras) en esta frase?\n\n"
            "'La llave de la casa está en la mesa de la sala'\n\n"
            "Cuenta cuidadosamente. Recuerda que 'sala' NO cuenta como una "
            "instancia de 'LA'."
        ),
        answer_format=FMT_ENTERO,
        solution=Solution(
            expected=4,
            method="numeric",
            tolerance=0.0,
            rationale=(
                "Apariciones de 'LA' como palabra:\n"
                "1. 'La llave' (inicio)\n"
                "2. 'de la casa'\n"
                "3. 'en la mesa'\n"
                "4. 'de la sala'\n"
                "Total: 4.\n\n"
                "Trampa: contar 'la' dentro de 'sala' (erróneo). "
                "O contar todas las letras 'L' (muy erróneo)."
            ),
        ),
    ),
    # ===================================================================
    # BATALLA 2: Clasificación — Conteo de categorías
    # ===================================================================
    # Humano: lee y cuenta los animales mencionados.
    # IA: a veces suma mal, o cuenta objetos que no son animales.
    # Ganador esperado: Plan-Execute (eficiente).
    Task(
        task_id="PONENCIA-BATALLA-2",
        category="math",
        difficulty="easy",
        variant=2,
        instruction=(
            "¿Cuántos animales diferentes se mencionan en esta frase?\n\n"
            "'El gato y el perro vieron al caballo en el camino.'\n\n"
            "Cuenta solo los animales, no los objetos o lugares."
        ),
        answer_format=FMT_ENTERO,
        solution=Solution(
            expected=3,
            method="numeric",
            tolerance=0.0,
            rationale=(
                "Animales mencionados: gato, perro, caballo.\n"
                "Total: 3.\n\n"
                "Trampa: contar 'camino' como animal (erróneo). "
                "O no darse cuenta de que 'caballo' está ahí."
            ),
        ),
    ),
    # ===================================================================
    # BATALLA 3: Lógica / Paradoja — Razonamiento puro
    # ===================================================================
    # Humano: entiende la paradoja al instante.
    # IA: a veces falla en la contradicción lógica, especialmente con
    #     reasoning effort bajo.
    # Ganador esperado: Multiagent (maneja la contradicción).
    Task(
        task_id="PONENCIA-BATALLA-3",
        category="math",
        difficulty="medium",
        variant=1,
        instruction=(
            "Una persona dice: 'Yo siempre miento'.\n\n"
            "¿Puede esta afirmación ser verdadera al mismo tiempo que es "
            "verdadera la declaración completa que hace?"
        ),
        answer_format=FMT_SI_NO,
        solution=Solution(
            expected="no",
            method="normalized_string",
            tolerance=0.0,
            rationale=(
                "Paradoja de la aserción: si la afirmación es verdadera, "
                "entonces es verdadero que siempre miente, lo cual significa "
                "que esta afirmación es una mentira, contradicción. "
                "Si es falsa, entonces no siempre miente, con lo que podría "
                "estar diciendo la verdad aquí, pero dijimos que es falsa. "
                "Contradicción lógica de ambos lados: NO es posible. "
                "Respuesta: NO (no puede ser ambas cosas simultáneamente)."
            ),
        ),
    ),
    # ===================================================================
    # BATALLA 4: Comparación de propiedades — Conteo de longitud
    # ===================================================================
    # Humano: ve tres palabras, cuenta letras mentalmente.
    # IA: a veces cuenta mal o confunde el orden.
    # Ganador esperado: Baseline (rápido y simple cuando no hay trampa).
    Task(
        task_id="PONENCIA-BATALLA-4",
        category="math",
        difficulty="easy",
        variant=3,
        instruction=(
            "¿Cuál de estas palabras es la más larga?\n\n"
            "A) FELICIDAD\n"
            "B) IMAGINACIÓN\n"
            "C) ETERNIDAD\n\n"
            "Responde solo la letra (A, B o C)."
        ),
        answer_format=FMT_LETRA,
        solution=Solution(
            expected="B",
            method="normalized_string",
            tolerance=0.0,
            rationale=(
                "Conteo de letras:\n"
                "A) FELICIDAD = 9 letras (F-E-L-I-C-I-D-A-D)\n"
                "B) IMAGINACIÓN = 11 letras (I-M-A-G-I-N-A-C-I-Ó-N)\n"
                "C) ETERNIDAD = 9 letras (E-T-E-R-N-I-D-A-D)\n"
                "La más larga: B (IMAGINACIÓN, 11 letras)."
            ),
        ),
    ),
)
