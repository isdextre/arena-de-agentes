"""
Las tres armas del combate.

Dos grupos de tests importan por encima del resto:

  * SEGURIDAD de `calculator`. El proyecto prohíbe `eval` y prohíbe
    ejecutar código generado por el agente. Si el modelo consigue colar
    `__import__('os')`, la garantía se cae y con ella la credibilidad de
    toda la ponencia.

  * RESOLUBILIDAD. Cada tarea MATH-* y DATA-* debe poder resolverse con
    estas herramientas. Un benchmark cuyas tareas no son resolubles con
    las armas disponibles no mide arquitecturas: mide frustración.
"""

from __future__ import annotations

import pytest

import benchmark as bm
import config
import tools
from events import EventBus, EventType
from tools import ToolError, ToolRegistry, calculator, query_data, read_document


# ===================================================================
# SEGURIDAD de calculator
# ===================================================================


@pytest.mark.parametrize(
    "ataque",
    [
        "__import__('os').system('dir')",
        "open('/etc/passwd').read()",
        "().__class__.__bases__[0].__subclasses__()",
        "eval('1+1')",
        "exec('x=1')",
        "globals()",
        "locals()",
        "[x for x in range(10)]",
        "lambda: 1",
        "(1).__class__",
        "print('hola')",
        "getattr(1, 'real')",
        "1 if True else 2",
        "x := 5",
        "f'{1+1}'",
        "{'a': 1}",
        "[1, 2, 3]",
        "1 and 2",
        "not 1",
        "1 < 2",
        "compile('1','','eval')",
        "vars()",
        "dir()",
        "input()",
        "breakpoint()",
    ],
)
def test_calculator_rechaza_todo_lo_que_no_sea_aritmetica(ataque):
    """Lista blanca estricta: solo números, operadores aritméticos y
    funciones puras. Todo lo demás se rechaza por construcción."""
    with pytest.raises(ToolError):
        calculator(ataque)


def test_calculator_no_usa_eval():
    """Verificación estructural: el módulo no debe contener llamadas a
    `eval` ni a `exec` en su código fuente."""
    import inspect

    fuente = inspect.getsource(tools)
    # Se buscan las llamadas, no la palabra en comentarios o docstrings.
    assert "eval(" not in fuente.replace("ast.parse", "").replace(
        "mode=\"eval\"", ""
    ), "tools.py contiene una llamada a eval()"
    assert "exec(" not in fuente, "tools.py contiene una llamada a exec()"


def test_calculator_rechaza_nombres_de_variable():
    with pytest.raises(ToolError, match="no permitido"):
        calculator("x + 1")


def test_calculator_rechaza_funciones_fuera_de_la_lista_blanca():
    with pytest.raises(ToolError, match="no permitida"):
        calculator("pow(2, 3)")


def test_calculator_rechaza_argumentos_por_nombre():
    with pytest.raises(ToolError, match="por nombre"):
        calculator("round(1.5, ndigits=0)")


# ---- topes anti-abuso ----------------------------------------------
# Una expresión que cuelga el proceso agotaría el round de 120 segundos
# por una razón que no es la arquitectura del agente.


def test_calculator_limita_el_exponente():
    with pytest.raises(ToolError, match="Exponente"):
        calculator("2 ** 1000000000")


def test_calculator_limita_la_longitud():
    with pytest.raises(ToolError, match="demasiado larga"):
        calculator("1+" * 300 + "1")


def test_calculator_limita_la_complejidad():
    with pytest.raises(ToolError, match="demasiado compleja"):
        calculator("(" * 60 + "1" + ")" * 60 + "+1" * 80)


def test_calculator_detecta_division_por_cero():
    with pytest.raises(ToolError, match="cero"):
        calculator("10 / 0")
    with pytest.raises(ToolError, match="cero"):
        calculator("10 % 0")


def test_calculator_rechaza_resultados_no_finitos():
    with pytest.raises(ToolError):
        calculator("10 ** 60 * 10 ** 60")


def test_calculator_rechaza_el_separador_de_miles():
    """`1,234` en Python es una tupla. El mensaje debe enseñar el formato
    correcto en vez de dar un error críptico."""
    with pytest.raises(ToolError, match="separador de miles"):
        calculator("1,234.56 * 2")


def test_calculator_rechaza_expresion_vacia():
    with pytest.raises(ToolError, match="vacía"):
        calculator("   ")


def test_calculator_rechaza_booleanos():
    with pytest.raises(ToolError, match="números"):
        calculator("True + 1")


# ===================================================================
# CORRECCIÓN de calculator
# ===================================================================


@pytest.mark.parametrize(
    "expresion,esperado",
    [
        ("2 + 3", "5"),
        ("10 / 4", "2.5"),
        ("7 // 2", "3"),
        ("7 % 3", "1"),
        ("2 ** 10", "1024"),
        ("-5 + 3", "-2"),
        ("abs(-7)", "7"),
        ("round(2.567, 2)", "2.57"),
        ("min(3, 1, 2)", "1"),
        ("max(3, 1, 2)", "3"),
        ("sqrt(144)", "12"),
        ("floor(2.9)", "2"),
        ("ceil(2.1)", "3"),
        ("(2 + 3) * 4", "20"),
    ],
)
def test_calculator_evalua_correctamente(expresion, esperado):
    assert calculator(expresion) == esperado


def test_calculator_es_determinista():
    """Condición del proyecto: las herramientas son deterministas."""
    expresion = "47*128.50 + 23*215.00 + 9*340.75"
    resultados = {calculator(expresion) for _ in range(20)}
    assert len(resultados) == 1


def test_calculator_devuelve_enteros_sin_decimal_sobrante():
    """Economía de tokens y claridad de formato: `5`, no `5.0`."""
    assert calculator("10 / 2") == "5"
    assert calculator("4.0 + 1.0") == "5"


# ===================================================================
# read_document
# ===================================================================


def test_read_document_devuelve_la_seccion_pedida():
    texto = read_document("POL-VIA-2026", "tarifas_diarias")
    assert "85.00" in texto
    assert "260.00" in texto


def test_read_document_sin_seccion_lista_las_secciones():
    """Volcar el documento completo se comería el presupuesto de tokens."""
    salida = read_document("POL-VIA-2026")
    assert "Secciones disponibles" in salida
    assert "tarifas_diarias" in salida
    # Y NO debe traer el contenido.
    assert "85.00" not in salida


def test_read_document_falla_con_un_documento_inexistente():
    with pytest.raises(ToolError, match="No existe el documento"):
        read_document("DOC-FANTASMA")


def test_read_document_sugiere_las_secciones_validas():
    """Un error útil permite al agente corregirse sin gastar otro golpe
    adivinando."""
    with pytest.raises(ToolError) as exc:
        read_document("POL-VIA-2026", "seccion_que_no_existe")
    mensaje = str(exc.value)
    assert "tarifas_diarias" in mensaje


@pytest.mark.parametrize("doc_id", sorted(bm.DOCUMENTS))
def test_todas_las_secciones_de_todos_los_documentos_son_legibles(doc_id):
    for seccion in bm.DOCUMENTS[doc_id]:
        texto = read_document(doc_id, seccion)
        assert len(texto) > 50


# ===================================================================
# query_data
# ===================================================================


def test_query_data_agrega_sin_agrupar():
    salida = query_data(
        "ventas_sucursales", aggregations=[{"column": "ingreso", "func": "sum"}]
    )
    assert "1721005" in salida


def test_query_data_filtra_y_cuenta():
    salida = query_data(
        "envios",
        filters=[{"column": "estado", "op": "==", "value": "entregado"}],
        aggregations=[{"column": "envio_id", "func": "count"}],
    )
    assert "45" in salida


def test_query_data_agrupa_ordena_y_recorta():
    salida = query_data(
        "ventas_sucursales",
        group_by=["sucursal"],
        aggregations=[{"column": "ingreso", "func": "sum"}],
        sort_by="sum_ingreso",
        descending=True,
        limit=1,
    )
    assert "Miraflores" in salida


def test_query_data_soporta_varias_agregaciones_a_la_vez():
    """DATA-H1 necesita conteo y dos sumas por transportista."""
    salida = query_data(
        "envios",
        group_by=["transportista"],
        aggregations=[
            {"column": "envio_id", "func": "count"},
            {"column": "costo", "func": "sum"},
            {"column": "dias_entrega", "func": "sum"},
        ],
    )
    assert "count_envio_id" in salida
    assert "sum_costo" in salida
    assert "sum_dias_entrega" in salida
    assert "LogiNorte" in salida


def test_query_data_cuenta_valores_unicos():
    """CONTRA-H1 necesita nunique de sucursal."""
    salida = query_data(
        "ventas_sucursales", aggregations=[{"column": "sucursal", "func": "nunique"}]
    )
    assert "7" in salida


def test_query_data_sin_agregacion_devuelve_filas():
    salida = query_data(
        "sensores_planta",
        filters=[{"column": "maquina", "op": "==", "value": "M-03"}],
        limit=3,
    )
    assert "maquina" in salida
    assert salida.count("M-03") == 3


def test_query_data_soporta_el_operador_in():
    salida = query_data(
        "envios",
        filters=[
            {"column": "transportista", "op": "in", "value": ["RutaSur", "LogiNorte"]}
        ],
        group_by=["transportista"],
    )
    assert "RutaSur" in salida
    assert "AndesCargo" not in salida


def test_query_data_soporta_comparaciones_numericas():
    salida = query_data(
        "empleados",
        filters=[{"column": "antiguedad_meses", "op": ">=", "value": 24}],
        aggregations=[{"column": "empleado_id", "func": "count"}],
    )
    assert "48" in salida


# ---- solo lectura --------------------------------------------------


def test_query_data_no_muta_el_dataset_original():
    """Las herramientas son de solo lectura. Si una consulta mutara la
    fuente, la ejecución 2 vería datos distintos de la 1 y las 1,200
    ejecuciones dejarían de ser comparables."""
    antes = bm.load_datasets()["envios"].copy()

    query_data(
        "envios",
        filters=[{"column": "estado", "op": "==", "value": "devuelto"}],
        group_by=["transportista"],
        aggregations=[{"column": "costo", "func": "sum"}],
    )

    despues = bm.load_datasets()["envios"]
    assert despues.equals(antes), "query_data mutó el dataset compartido"


def test_consultas_repetidas_dan_el_mismo_resultado():
    args = dict(
        dataset_id="empleados",
        group_by=["area"],
        aggregations=[{"column": "salario", "func": "mean"}],
        sort_by="mean_salario",
    )
    resultados = {query_data(**args) for _ in range(10)}
    assert len(resultados) == 1


# ---- errores útiles ------------------------------------------------


def test_query_data_falla_con_dataset_inexistente():
    with pytest.raises(ToolError, match="No existe el dataset"):
        query_data("dataset_fantasma")


def test_query_data_sugiere_las_columnas_validas():
    with pytest.raises(ToolError) as exc:
        query_data(
            "envios", filters=[{"column": "columna_fantasma", "op": "==", "value": 1}]
        )
    assert "transportista" in str(exc.value)


def test_query_data_rechaza_una_agregacion_no_permitida():
    with pytest.raises(ToolError, match="no permitida"):
        query_data("envios", aggregations=[{"column": "costo", "func": "hackear"}])


def test_query_data_rechaza_un_operador_no_permitido():
    with pytest.raises(ToolError, match="no permitido"):
        query_data(
            "envios", filters=[{"column": "costo", "op": "=~", "value": 1}]
        )


def test_query_data_rechaza_un_filtro_incompleto():
    with pytest.raises(ToolError, match="faltan"):
        query_data("envios", filters=[{"column": "costo"}])


def test_query_data_no_evalua_expresiones_de_pandas():
    """La interfaz es declarativa a propósito: aceptar una expresión sería
    ejecutar código generado por el modelo."""
    import inspect

    firma = inspect.signature(query_data)
    for prohibido in ("query", "expr", "expression", "eval", "code", "lambda"):
        assert prohibido not in firma.parameters, (
            f"query_data acepta '{prohibido}': eso abriría la puerta a "
            f"ejecutar código del agente"
        )


def test_query_data_recorta_resultados_enormes():
    """Una tabla de 180 filas se comería el presupuesto de tokens."""
    salida = query_data("sensores_planta")
    assert "filas más" in salida
    assert salida.count("\n") <= tools.MAX_ROWS_RETURNED + 3


# ===================================================================
# RESOLUBILIDAD: las tareas se pueden resolver con estas armas
# ===================================================================


@pytest.mark.parametrize(
    "task_id,expresion",
    [
        ("MATH-E1", "47*128.50 + 23*215.00 + 9*340.75"),
        ("MATH-E2", "4250 - 18*12.5 + 310"),
        ("MATH-M1", "18400 * 0.93 * 1.18"),
        ("MATH-M2", "180//4 + 180//6 + 180//9"),
        ("MATH-H1", "60000 * 0.0135 / (1 - (1.0135) ** -24)"),
        ("MATH-H2", "(13600 - 22*500) / (35 - 22)"),
    ],
)
def test_cada_tarea_matematica_es_resoluble_con_calculator(task_id, expresion):
    """Se resuelve la tarea con la herramienta y se compara con la
    respuesta correcta del benchmark."""
    obtenido = float(calculator(expresion))
    esperado = float(bm.get_task(task_id).solution.expected)
    tolerancia = max(bm.get_task(task_id).solution.tolerance, 0.01)
    assert obtenido == pytest.approx(esperado, abs=tolerancia)


def test_data_e1_es_resoluble():
    salida = query_data(
        "ventas_sucursales", aggregations=[{"column": "ingreso", "func": "sum"}]
    )
    esperado = bm.get_task("DATA-E1").solution.expected
    assert f"{esperado:.2f}".rstrip("0").rstrip(".") in salida.replace(",", "")


def test_data_m1_es_resoluble():
    salida = query_data(
        "ventas_sucursales",
        group_by=["sucursal"],
        aggregations=[{"column": "ingreso", "func": "sum"}],
        sort_by="sum_ingreso",
        descending=True,
        limit=1,
    )
    assert str(bm.get_task("DATA-M1").solution.expected) in salida


def test_data_m2_es_resoluble():
    """La herramienta devuelve el valor crudo (59.1767); el agente debe
    redondearlo al formato pedido (2 decimales). Se verifica que ese
    redondeo dé exactamente la respuesta correcta del benchmark."""
    salida = query_data(
        "sensores_planta",
        filters=[{"column": "maquina", "op": "==", "value": "M-03"}],
        aggregations=[{"column": "temperatura_c", "func": "mean"}],
    )
    assert "mean(temperatura_c)" in salida

    crudo = float(salida.split("=")[-1].strip())
    esperado = float(bm.get_task("DATA-M2").solution.expected)
    assert round(crudo, 2) == pytest.approx(esperado, abs=0.01)


def test_data_h1_es_resoluble_en_dos_pasos():
    """La tarea difícil requiere combinar `query_data` con `calculator`:
    agrupar para obtener las sumas, y dividir con la calculadora."""
    salida = query_data(
        "envios",
        group_by=["transportista"],
        aggregations=[
            {"column": "envio_id", "func": "count"},
            {"column": "costo", "func": "sum"},
            {"column": "dias_entrega", "func": "sum"},
        ],
    )
    # El agente lee la tabla, descarta a quien tenga menos de 8 envíos y
    # divide. Se replica ese razonamiento aquí.
    filas = [l.split(" | ") for l in salida.strip().splitlines()[1:]]
    metricas = []
    for transportista, n, costo, dias in filas:
        if int(n) >= 8:
            metricas.append(float(calculator(f"{costo} / {dias}")))

    esperado = float(bm.get_task("DATA-H1").solution.expected)
    assert round(min(metricas), 2) == pytest.approx(esperado, abs=0.01)


def test_data_h2_es_resoluble_en_dos_pasos():
    salida = query_data(
        "empleados",
        filters=[{"column": "antiguedad_meses", "op": ">=", "value": 24}],
        group_by=["area"],
        aggregations=[{"column": "salario", "func": "mean"}],
        sort_by="mean_salario",
        descending=True,
    )
    filas = [l.split(" | ") for l in salida.strip().splitlines()[1:]]
    valores = [float(f[1]) for f in filas]
    diferencia = float(calculator(f"{max(valores)} - {min(valores)}"))

    esperado = float(bm.get_task("DATA-H2").solution.expected)
    assert diferencia == pytest.approx(esperado, abs=0.05)


def test_contra_h1_es_resoluble():
    salida = query_data(
        "ventas_sucursales",
        aggregations=[{"column": "sucursal", "func": "nunique"}],
    )
    assert "7" in salida


@pytest.mark.parametrize(
    "task", [t for t in bm.TASKS if t.documents], ids=lambda t: t.task_id
)
def test_los_documentos_de_cada_tarea_son_accesibles(task):
    """Si una tarea referencia un documento que `read_document` no puede
    servir, es imposible de resolver."""
    for doc_id in task.documents:
        salida = read_document(doc_id)
        assert "Secciones disponibles" in salida


@pytest.mark.parametrize(
    "task", [t for t in bm.TASKS if t.datasets], ids=lambda t: t.task_id
)
def test_los_datasets_de_cada_tarea_son_consultables(task):
    for ds_id in task.datasets:
        salida = query_data(ds_id, limit=1)
        assert salida and "Error" not in salida


# ===================================================================
# REGISTRO, EVENTOS Y MANEJO DE ERRORES
# ===================================================================


def test_el_registro_emite_eventos_de_inicio_y_fin():
    bus = EventBus()
    registro = ToolRegistry(bus=bus)
    registro.call("calculator", {"expression": "2+2"})

    tipos = [e.type for e in bus.events]
    assert tipos == [EventType.TOOL_CALL_STARTED, EventType.TOOL_CALL_FINISHED]


def test_el_evento_de_fin_trae_lo_que_la_tui_necesita():
    bus = EventBus()
    ToolRegistry(bus=bus).call("calculator", {"expression": "6*7"})

    p = bus.events_of(EventType.TOOL_CALL_FINISHED)[0].payload
    assert p["tool_name"] == "calculator"
    assert p["ok"] is True
    assert p["tool_result"] == "42"


def test_un_error_de_herramienta_se_devuelve_como_observacion():
    """Equivocarse al usar una herramienta es parte del comportamiento que
    se está midiendo, no una excusa para abortar la ejecución."""
    registro = ToolRegistry()
    resultado, ok = registro.call("calculator", {"expression": "1/0"})

    assert ok is False
    assert "Error" in resultado
    assert "cero" in resultado


def test_una_herramienta_inexistente_no_lanza():
    registro = ToolRegistry()
    resultado, ok = registro.call("martillo", {})
    assert ok is False
    assert "No existe la herramienta" in resultado
    assert "calculator" in resultado  # sugiere las válidas


def test_argumentos_invalidos_no_lanzan():
    registro = ToolRegistry()
    resultado, ok = registro.call("calculator", {"argumento_inventado": 1})
    assert ok is False
    assert "Error" in resultado


def test_el_registro_cuenta_las_llamadas_por_herramienta():
    registro = ToolRegistry()
    registro.call("calculator", {"expression": "1+1"})
    registro.call("calculator", {"expression": "2+2"})
    registro.call("read_document", {"doc_id": "POL-VIA-2026"})

    assert registro.call_count == {"calculator": 2, "read_document": 1}


def test_el_error_tambien_se_registra_como_evento():
    """La TUI debe mostrar el arma trabada, no ocultarla."""
    bus = EventBus()
    ToolRegistry(bus=bus).call("calculator", {"expression": "1/0"})

    p = bus.events_of(EventType.TOOL_CALL_FINISHED)[0].payload
    assert p["ok"] is False


# ===================================================================
# ESQUEMAS PARA LA API
# ===================================================================


def test_hay_exactamente_tres_herramientas():
    """Condición 4: tres herramientas idénticas para los tres agentes."""
    assert len(tools.TOOL_SCHEMAS) == 3
    assert len(tools.TOOL_FUNCTIONS) == 3


def test_los_nombres_coinciden_con_la_configuracion():
    nombres_schema = {s["name"] for s in tools.TOOL_SCHEMAS}
    assert nombres_schema == set(config.TOOL_NAMES)
    assert nombres_schema == set(tools.TOOL_FUNCTIONS)


@pytest.mark.parametrize("schema", tools.TOOL_SCHEMAS, ids=lambda s: s["name"])
def test_cada_esquema_tiene_la_forma_verificada_de_la_api(schema):
    """Forma verificada contra la Responses API de gpt-6-luna el
    2026-12-10: items planos, sin anidar bajo 'function'."""
    assert schema["type"] == "function"
    assert "name" in schema
    assert "function" not in schema, (
        "la Responses API usa items planos, no anidados bajo 'function'"
    )
    assert len(schema["description"]) > 30
    params = schema["parameters"]
    assert params["type"] == "object"
    assert "properties" in params
    assert "required" in params
    assert params["additionalProperties"] is False


@pytest.mark.parametrize("schema", tools.TOOL_SCHEMAS, ids=lambda s: s["name"])
def test_los_parametros_requeridos_existen_en_properties(schema):
    props = set(schema["parameters"]["properties"])
    requeridos = set(schema["parameters"]["required"])
    assert requeridos <= props, f"requeridos no declarados: {requeridos - props}"


@pytest.mark.parametrize("schema", tools.TOOL_SCHEMAS, ids=lambda s: s["name"])
def test_la_firma_de_la_funcion_acepta_los_parametros_del_esquema(schema):
    """Si el esquema anuncia un parámetro que la función no acepta, el
    agente lo usará y la herramienta fallará con TypeError."""
    import inspect

    funcion = tools.TOOL_FUNCTIONS[schema["name"]]
    firma = inspect.signature(funcion)

    for parametro in schema["parameters"]["properties"]:
        assert parametro in firma.parameters, (
            f"el esquema de '{schema['name']}' anuncia '{parametro}' pero la "
            f"función no lo acepta"
        )


def test_el_registro_entrega_los_mismos_esquemas_a_todos():
    """Condición 4: las armas son idénticas para los tres agentes."""
    a, b = ToolRegistry(), ToolRegistry()
    assert a.schemas == b.schemas == tools.TOOL_SCHEMAS


# ===================================================================
# Las herramientas no filtran respuestas correctas
# ===================================================================


def test_ninguna_herramienta_expone_el_modulo_de_soluciones():
    """Las herramientas sirven contenido legítimo (documentos y datos),
    que es justo lo que el agente necesita. Lo que no deben poder servir
    es la respuesta correcta."""
    registro = ToolRegistry()

    # No hay forma de pedirle a `read_document` una "sección" de soluciones.
    _, ok = registro.call("read_document", {"doc_id": "benchmark"})
    assert ok is False

    # Ni de consultar un dataset de respuestas.
    for inventado in ("solutions", "answers", "respuestas", "solution"):
        _, ok = registro.call("query_data", {"dataset_id": inventado})
        assert ok is False, f"query_data sirvió un dataset '{inventado}'"
