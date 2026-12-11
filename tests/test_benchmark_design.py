"""
Invariantes estructurales del diseño del benchmark.

Estos tests no verifican respuestas (eso es `test_benchmark_answers.py`):
verifican que el DISEÑO sea el que se pre-registró. Si alguien agrega una
tarea, borra una variante o rompe la grilla 5x3x2, aquí falla.
"""

from __future__ import annotations

from collections import Counter

import pytest

import benchmark as bm


# ===================================================================
# La grilla 5 x 3 x 2
# ===================================================================


def test_hay_exactamente_30_tareas():
    assert len(bm.TASKS) == 30


def test_los_ids_son_unicos():
    duplicados = [tid for tid, n in Counter(t.task_id for t in bm.TASKS).items() if n > 1]
    assert duplicados == [], f"ids duplicados: {duplicados}"


def test_la_grilla_esta_completa_y_balanceada():
    """5 categorías x 3 dificultades x 2 variantes, sin huecos ni excesos."""
    celdas = Counter((t.category, t.difficulty) for t in bm.TASKS)

    for cat in bm.CATEGORIES:
        for dif in bm.DIFFICULTIES:
            assert celdas[(cat, dif)] == 2, (
                f"la celda ({cat}, {dif}) tiene {celdas[(cat, dif)]} tareas, "
                f"se esperaban 2"
            )

    assert len(celdas) == 15, "hay celdas fuera de la grilla declarada"


def test_las_variantes_son_1_y_2_en_cada_celda():
    por_celda: dict[tuple[str, str], list[int]] = {}
    for t in bm.TASKS:
        por_celda.setdefault((t.category, t.difficulty), []).append(t.variant)

    for celda, variantes in por_celda.items():
        assert sorted(variantes) == [1, 2], f"{celda} tiene variantes {sorted(variantes)}"


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_el_id_es_coherente_con_sus_metadatos(task: bm.Task):
    """El id codifica categoría, dificultad y variante: no debe mentir."""
    prefijos = {
        "math": "MATH",
        "doc": "DOC",
        "data": "DATA",
        "multistep": "MULTI",
        "contradiction": "CONTRA",
    }
    letras = {"easy": "E", "medium": "M", "hard": "H"}

    esperado = f"{prefijos[task.category]}-{letras[task.difficulty]}{task.variant}"
    assert task.task_id == esperado


# ===================================================================
# Referencias a documentos y datasets
# ===================================================================


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_los_documentos_referenciados_existen(task: bm.Task):
    for doc_id in task.documents:
        assert doc_id in bm.DOCUMENTS, f"{task.task_id} referencia doc inexistente {doc_id}"
        assert doc_id in bm.DOCUMENT_TITLES, f"{doc_id} no tiene título declarado"
        assert bm.DOCUMENTS[doc_id], f"{doc_id} no tiene secciones"


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_los_datasets_referenciados_existen(task: bm.Task):
    for ds_id in task.datasets:
        assert ds_id in bm.DATASET_IDS, f"{task.task_id} referencia dataset inexistente {ds_id}"
        assert ds_id in bm.DATASET_DESCRIPTIONS, f"{ds_id} no tiene descripción declarada"


def test_todos_los_documentos_declarados_se_usan():
    """Un documento que ninguna tarea usa es peso muerto en el prompt."""
    usados = {d for t in bm.TASKS for d in t.documents}
    sin_usar = set(bm.DOCUMENTS) - usados
    assert sin_usar == set(), f"documentos definidos pero nunca usados: {sin_usar}"


def test_todos_los_datasets_declarados_se_usan():
    usados = {d for t in bm.TASKS for d in t.datasets}
    sin_usar = set(bm.DATASET_IDS) - usados
    assert sin_usar == set(), f"datasets definidos pero nunca usados: {sin_usar}"


# ===================================================================
# Coherencia de la definición de cada tarea
# ===================================================================


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_la_instruccion_y_el_formato_estan_poblados(task: bm.Task):
    assert len(task.instruction.strip()) > 40, "instrucción sospechosamente corta"
    assert len(task.answer_format.strip()) > 20, "formato de respuesta sin especificar"


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_la_solucion_es_coherente_con_su_metodo(task: bm.Task):
    sol = task.solution
    assert sol.method in ("numeric", "normalized_string")

    if sol.method == "numeric":
        assert isinstance(sol.expected, (int, float)), (
            f"{task.task_id}: método numeric pero expected es {type(sol.expected)}"
        )
        assert sol.tolerance >= 0.0
    else:
        assert isinstance(sol.expected, str) and sol.expected.strip(), (
            f"{task.task_id}: método normalized_string pero expected no es texto"
        )
        assert sol.tolerance == 0.0, "la tolerancia no aplica a comparación de texto"


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_toda_solucion_documenta_su_procedencia(task: bm.Task):
    """Ninguna respuesta correcta entra al benchmark sin explicar de dónde
    sale. Es lo que permite auditar el juez."""
    assert len(task.solution.rationale.strip()) > 30, (
        f"{task.task_id}: la solución no documenta cómo se obtiene"
    )


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_las_tareas_math_no_dependen_de_fuentes_externas(task: bm.Task):
    """Las tareas de razonamiento matemático deben resolverse solo con
    `calculator`: si necesitaran un documento, medirían otra cosa."""
    if task.category == "math":
        assert task.documents == ()
        assert task.datasets == ()


@pytest.mark.parametrize("task", bm.TASKS, ids=lambda t: t.task_id)
def test_las_tareas_multietapa_cruzan_al_menos_dos_pasos(task: bm.Task):
    """Una tarea 'multietapa' que no cruza fuentes ni exige una operación
    derivada estaría mal clasificada."""
    if task.category == "multistep":
        fuentes = len(task.documents) + len(task.datasets)
        assert fuentes >= 1, "una tarea multietapa sin ninguna fuente no encadena nada"


def test_las_tareas_difíciles_de_multietapa_cruzan_documento_y_dataset():
    """El salto de dificultad en multietapa es cruzar las dos superficies."""
    for task in bm.tasks_for(category="multistep", difficulty="hard"):
        assert task.documents, f"{task.task_id} no usa documento"
        assert task.datasets, f"{task.task_id} no usa dataset"
