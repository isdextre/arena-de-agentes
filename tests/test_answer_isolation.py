"""
La regla de aislamiento de respuestas, como invariante ejecutable.

Regla
-----
Las respuestas correctas viven en el evaluador y NUNCA llegan a los
agentes ni al verificador interno del multiagente.

Lo único que cruza hacia el LLM es `Task.agent_view()`. Este archivo
verifica esa frontera por dos vías:

  1. ESTRUCTURAL (garantía fuerte). El payload solo contiene claves de
     una lista blanca, y en ningún nivel de anidamiento aparece un objeto
     `Solution`, un campo `expected` ni un `rationale`. Esto es airtight:
     si alguien agrega un campo al payload, el test falla aunque el campo
     no contenga la respuesta.

  2. LITERAL (defensa en profundidad). El texto serializado del payload
     no debe contener la representación de la respuesta numérica.
     Esta vía tiene un límite honesto, documentado más abajo: para
     respuestas que son enteros pequeños o palabras muy comunes del
     español, la búsqueda por substring no es informativa. Ahí la
     garantía la da la vía estructural.
"""

from __future__ import annotations

import json
import re

import pytest

import benchmark as bm

# Claves permitidas en el payload que ve el modelo. Cualquier otra es un
# cambio no revisado de la frontera.
CLAVES_PERMITIDAS_RAIZ = {"task_id", "instruction", "answer_format", "catalogo"}
CLAVES_PERMITIDAS_CATALOGO = {"documentos", "datasets"}
CLAVES_PERMITIDAS_DOC = {"doc_id", "titulo", "secciones"}
CLAVES_PERMITIDAS_DS = {"dataset_id", "descripcion", "columnas"}

# Nombres que delatan una fuga si aparecen como clave en cualquier nivel.
CLAVES_PROHIBIDAS = {
    "solution",
    "expected",
    "rationale",
    "answer",
    "respuesta",
    "correct",
    "tolerance",
    "method",
    "eval_method",
}


def payload_json(task: bm.Task) -> str:
    return json.dumps(task.agent_view(), ensure_ascii=False, sort_keys=True)


# ===================================================================
# 1. Vía estructural
# ===================================================================


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_el_payload_solo_tiene_las_claves_de_la_lista_blanca(task: bm.Task):
    vista = task.agent_view()

    assert set(vista) == CLAVES_PERMITIDAS_RAIZ, (
        f"{task.task_id}: el payload cambió de forma. "
        f"Inesperadas: {set(vista) - CLAVES_PERMITIDAS_RAIZ}. "
        f"Faltantes: {CLAVES_PERMITIDAS_RAIZ - set(vista)}."
    )

    assert set(vista["catalogo"]) <= CLAVES_PERMITIDAS_CATALOGO

    for doc in vista["catalogo"].get("documentos", []):
        assert set(doc) == CLAVES_PERMITIDAS_DOC
    for ds in vista["catalogo"].get("datasets", []):
        assert set(ds) == CLAVES_PERMITIDAS_DS


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_ninguna_clave_prohibida_en_ningun_nivel(task: bm.Task):
    def recorrer(nodo, ruta: str = "$"):
        if isinstance(nodo, dict):
            for clave, valor in nodo.items():
                assert clave.lower() not in CLAVES_PROHIBIDAS, (
                    f"{task.task_id}: clave prohibida '{clave}' en {ruta}"
                )
                recorrer(valor, f"{ruta}.{clave}")
        elif isinstance(nodo, (list, tuple)):
            for i, item in enumerate(nodo):
                recorrer(item, f"{ruta}[{i}]")

    recorrer(task.agent_view())


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_ningun_objeto_solution_sobrevive_a_la_serializacion(task: bm.Task):
    """El payload debe ser JSON puro. Un `Solution` anidado haría fallar
    `json.dumps`, pero un `Solution` convertido a dict pasaría: por eso
    además se comprueba que ningún valor del payload sea un Solution."""
    vista = task.agent_view()
    json.dumps(vista, ensure_ascii=False)  # no debe lanzar

    def recorrer(nodo):
        assert not isinstance(nodo, bm.Solution), "un Solution llegó al payload"
        assert not isinstance(nodo, bm.Task), "un Task completo llegó al payload"
        if isinstance(nodo, dict):
            for v in nodo.values():
                recorrer(v)
        elif isinstance(nodo, (list, tuple)):
            for v in nodo:
                recorrer(v)

    recorrer(vista)


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_el_payload_no_expone_contenido_de_documentos(task: bm.Task):
    """El catálogo lista secciones por NOMBRE, no por contenido. Si el
    texto de una sección viajara en el payload, el agente resolvería
    tareas documentales sin usar `read_document` y la comparación entre
    arquitecturas quedaría contaminada."""
    serializado = payload_json(task)

    for doc_id in task.documents:
        for nombre, texto in bm.DOCUMENTS[doc_id].items():
            # Se compara un fragmento representativo del cuerpo, no el
            # encabezado (que sí puede coincidir con el título).
            cuerpo = re.sub(r"\s+", " ", texto)[80:200]
            assert cuerpo not in serializado, (
                f"{task.task_id}: el contenido de {doc_id}/{nombre} viaja en "
                f"el payload"
            )


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_el_payload_no_expone_valores_de_los_datasets(task: bm.Task):
    """El catálogo lista columnas, no filas."""
    serializado = payload_json(task)

    for ds_id in task.datasets:
        df = bm.load_datasets()[ds_id]
        # Se toma la primera fila completa como huella.
        huella = ",".join(str(v) for v in df.iloc[0].tolist())
        assert huella not in serializado, (
            f"{task.task_id}: filas de {ds_id} viajan en el payload"
        )


# ===================================================================
# 2. Vía literal (defensa en profundidad)
# ===================================================================

# Respuestas donde la búsqueda por substring NO es informativa, con el
# motivo explícito. Se excluyen del escaneo literal, no de la vía
# estructural, que sigue cubriéndolas.
EXENTAS_DEL_ESCANEO_LITERAL = {
    # Enteros de una o dos cifras: aparecen inevitablemente dentro de
    # otros números del enunciado ("30 días", "3 horas", "99.00%").
    "MATH-M2": "95 — entero de dos cifras",
    "DOC-M1": "10 — entero de dos cifras",
    "DATA-E2": "45 — entero de dos cifras",
    "MULTI-M2": "3 — entero de una cifra",
    "MULTI-H1": "10 — entero de dos cifras",
    "CONTRA-H1": "2 — entero de una cifra",
    # Palabra muy común del español: 'no' aparece en instrucciones
    # legítimas como "no incluyas transporte".
    "CONTRA-E1": "'no' — palabra funcional del idioma",
}


def representaciones_numericas(valor: float) -> set[str]:
    """Formas en que un número podría aparecer escrito en el payload.

    Las formas sin decimales (`,.0f` y `int()`) solo se incluyen cuando el
    valor ES entero. Incluirlas siempre redondearía 2.59 a "3" y haría
    match con cualquier "3" del enunciado: un falso positivo que no dice
    nada sobre una fuga.
    """
    formas = {
        f"{valor:.2f}",
        f"{valor:.1f}",
        f"{valor:,.2f}",
        str(valor),
    }
    if float(valor).is_integer():
        formas.add(f"{valor:,.0f}")
        formas.add(str(int(valor)))
    return formas


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_la_respuesta_no_aparece_literalmente_en_el_payload(task: bm.Task):
    if task.task_id in EXENTAS_DEL_ESCANEO_LITERAL:
        pytest.skip(
            f"escaneo literal no informativo: "
            f"{EXENTAS_DEL_ESCANEO_LITERAL[task.task_id]}"
        )

    serializado = payload_json(task)
    sol = task.solution

    if sol.method == "numeric":
        encontradas = [
            forma for forma in representaciones_numericas(float(sol.expected))
            if forma in serializado
        ]
        assert encontradas == [], (
            f"{task.task_id}: la respuesta aparece en el payload como "
            f"{encontradas}"
        )
    else:
        assert str(sol.expected).lower() not in serializado.lower(), (
            f"{task.task_id}: la respuesta '{sol.expected}' aparece en el payload"
        )


def test_la_lista_de_exenciones_no_crece_en_silencio():
    """Cada exención del escaneo literal debe corresponder a una tarea
    real y estar justificada. Si alguien agrega exenciones para silenciar
    un fallo, esto lo hace visible en el diff."""
    for task_id, motivo in EXENTAS_DEL_ESCANEO_LITERAL.items():
        assert task_id in bm.TASKS_BY_ID, f"exención para tarea inexistente: {task_id}"
        assert len(motivo) > 10, f"exención sin motivo documentado: {task_id}"

    # Son 7 de 30. Si sube mucho, la vía literal pierde valor y hay que
    # revisar el diseño de los formatos de respuesta.
    assert len(EXENTAS_DEL_ESCANEO_LITERAL) <= 8, (
        "demasiadas exenciones: el escaneo literal dejó de aportar"
    )


# ===================================================================
# 3. El verificador del multiagente no recibe trato distinto
# ===================================================================


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_agent_view_es_estable_y_sin_estado(task: bm.Task):
    """Dos llamadas devuelven lo mismo. Si `agent_view()` dependiera de
    quién la llama, se podría colar una variante privilegiada para el
    verificador interno sin que se note."""
    assert task.agent_view() == task.agent_view()


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_metadata_tampoco_filtra_la_respuesta(task: bm.Task):
    """`metadata()` alimenta el análisis estadístico. Describe el diseño,
    no la solución: solo puede exponer el MÉTODO de evaluación."""
    meta = task.metadata()
    serializado = json.dumps(meta, ensure_ascii=False)

    assert "expected" not in meta
    assert "rationale" not in meta
    assert "tolerance" not in meta

    if task.solution.method == "numeric":
        for forma in representaciones_numericas(float(task.solution.expected)):
            # Solo se exige para valores de 3 cifras o más, por el mismo
            # motivo documentado en EXENTAS_DEL_ESCANEO_LITERAL.
            if len(forma.replace(".", "").replace(",", "").lstrip("-")) >= 3:
                assert forma not in serializado, (
                    f"{task.task_id}: metadata() expone {forma}"
                )
