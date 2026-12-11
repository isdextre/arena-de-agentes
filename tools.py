"""
tools.py — las tres armas del combate (condición 4).

    calculator      aritmética segura, validada con AST. Prohibido `eval`.
    read_document   secciones de los documentos sintéticos en memoria.
    query_data      filtrado, agrupación y agregación con Pandas.

Idénticas para ReAct, Plan-and-Execute y Multiagente. Baseline pelea sin
ninguna: es el control experimental.

Garantías de seguridad
----------------------
  * Deterministas: la misma entrada da la misma salida, siempre.
  * Solo lectura: ninguna herramienta muta documentos ni datasets.
  * Sin internet y sin sistema de archivos.
  * Sin ejecución de código generado por el agente. `calculator` valida un
    AST y rechaza todo lo que no sea aritmética; `query_data` recibe
    filtros DECLARATIVOS, no expresiones de Pandas.

Por qué `query_data` es declarativo y no una expresión
------------------------------------------------------
Aceptar `df.query("...")` o un `lambda` del agente sería ejecutar código
generado por el modelo, justo lo que el proyecto prohíbe. En su lugar el
agente describe QUÉ quiere (columna, operador, valor) y la herramienta
construye la operación. Es menos flexible a propósito.

Economía de tokens
------------------
El techo es de 8,000 tokens acumulados por ejecución y el razonamiento ya
consume su parte. Las salidas de estas herramientas se devuelven compactas
y con tope de filas: una respuesta verbosa se come el presupuesto del
agente y lo hace perder por una razón que no es su arquitectura.
"""

from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

import benchmark as bm
import config
from events import EventBus, EventType


class ToolError(Exception):
    """Error de uso de una herramienta.

    Se devuelve al agente como observación para que pueda corregirse: un
    argumento mal puesto no debe matar la ejecución. El runner solo marca
    `tool_error` cuando la herramienta falla de forma irrecuperable.
    """


# ===================================================================
# 1. calculator — aritmética validada con AST
# ===================================================================
# Prohibido `eval`. Se parsea la expresión, se recorre el árbol y se
# rechaza cualquier nodo que no sea aritmética pura.

_OPERADORES_BINARIOS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_OPERADORES_UNARIOS: dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Funciones permitidas. Todas puras, deterministas y sin efectos.
_FUNCIONES: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": lambda *a: sum(a if len(a) > 1 else a[0]),
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
}

# Topes anti-abuso. `2 ** 10**9` colgaría el proceso y agotaría el round
# por una razón que no es la arquitectura del agente.
MAX_EXPRESSION_CHARS = 500
MAX_AST_NODES = 200
MAX_POW_EXPONENT = 64
MAX_ABS_RESULT = 1e15


def _evaluar_nodo(nodo: ast.AST) -> float | int:
    """Evalúa un nodo del AST. Todo lo no contemplado se rechaza."""
    if isinstance(nodo, ast.Expression):
        return _evaluar_nodo(nodo.body)

    if isinstance(nodo, ast.Constant):
        if isinstance(nodo.value, bool) or not isinstance(nodo.value, (int, float)):
            raise ToolError(
                f"Solo se admiten números. Recibido: {nodo.value!r}."
            )
        return nodo.value

    if isinstance(nodo, ast.BinOp):
        tipo = type(nodo.op)
        if tipo not in _OPERADORES_BINARIOS:
            raise ToolError(f"Operador no permitido: {tipo.__name__}.")
        izq = _evaluar_nodo(nodo.left)
        der = _evaluar_nodo(nodo.right)

        if tipo is ast.Pow and abs(der) > MAX_POW_EXPONENT:
            raise ToolError(
                f"Exponente demasiado grande ({der}). El máximo es "
                f"{MAX_POW_EXPONENT}."
            )
        if tipo in (ast.Div, ast.FloorDiv, ast.Mod) and der == 0:
            raise ToolError("División por cero.")

        try:
            return _OPERADORES_BINARIOS[tipo](izq, der)
        except (OverflowError, ValueError) as exc:
            raise ToolError(f"Operación aritmética inválida: {exc}") from None

    if isinstance(nodo, ast.UnaryOp):
        tipo = type(nodo.op)
        if tipo not in _OPERADORES_UNARIOS:
            raise ToolError(f"Operador unario no permitido: {tipo.__name__}.")
        return _OPERADORES_UNARIOS[tipo](_evaluar_nodo(nodo.operand))

    if isinstance(nodo, ast.Tuple):
        # `1,234.56` se parsea como tupla. Es el error humano más frecuente
        # al escribir cifras, así que merece un mensaje que enseñe el
        # formato en vez de un genérico "elemento no permitido".
        #
        # Esta comprobación vive en el AST y no sobre el texto crudo a
        # propósito: una guardia que buscara comas en el string rechazaría
        # también `min(3, 1, 2)`, que es legítimo.
        raise ToolError(
            "Hay una coma suelta en la expresión. Si querías un separador "
            "de miles, no lo uses: escribe 1234.56, no 1,234.56."
        )

    if isinstance(nodo, ast.Call):
        if not isinstance(nodo.func, ast.Name):
            raise ToolError("Solo se admiten llamadas a funciones por nombre.")
        nombre = nodo.func.id
        if nombre not in _FUNCIONES:
            raise ToolError(
                f"Función no permitida: '{nombre}'. "
                f"Disponibles: {', '.join(sorted(_FUNCIONES))}."
            )
        if nodo.keywords:
            raise ToolError("No se admiten argumentos por nombre.")
        argumentos = [_evaluar_nodo(a) for a in nodo.args]
        try:
            return _FUNCIONES[nombre](*argumentos)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ToolError(f"Error al llamar '{nombre}': {exc}") from None

    # Todo lo demás —nombres, atributos, subscripts, comprensiones,
    # lambdas, walrus, f-strings— se rechaza explícitamente.
    raise ToolError(
        f"Elemento no permitido en una expresión aritmética: "
        f"{type(nodo).__name__}."
    )


def calculator(expression: str) -> str:
    """Evalúa una expresión aritmética.

    No usa `eval`. Parsea la expresión a un AST y recorre el árbol
    admitiendo solo números, operadores aritméticos y una lista blanca de
    funciones puras.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("La expresión está vacía.")

    expresion = expression.strip()
    if len(expresion) > MAX_EXPRESSION_CHARS:
        raise ToolError(
            f"La expresión es demasiado larga ({len(expresion)} caracteres, "
            f"máximo {MAX_EXPRESSION_CHARS})."
        )

    try:
        arbol = ast.parse(expresion, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"Expresión mal formada: {exc.msg}.") from None

    n_nodos = sum(1 for _ in ast.walk(arbol))
    if n_nodos > MAX_AST_NODES:
        raise ToolError(
            f"La expresión es demasiado compleja ({n_nodos} nodos, máximo "
            f"{MAX_AST_NODES}). Divídela en varios pasos."
        )

    resultado = _evaluar_nodo(arbol)

    if isinstance(resultado, float) and (
        math.isnan(resultado) or math.isinf(resultado)
    ):
        raise ToolError("El resultado no es un número finito.")

    # El tope de magnitud aplica a enteros Y a flotantes. Python tiene
    # enteros de precisión arbitraria, así que `10**60 * 10**60` no
    # desborda: produce un entero gigante que ningún resultado legítimo
    # de este benchmark necesita, y que gastaría tokens del agente al
    # imprimirse.
    if abs(resultado) > MAX_ABS_RESULT:
        raise ToolError(
            f"El resultado excede el rango representable con precisión "
            f"({MAX_ABS_RESULT:.0e})."
        )

    # Se devuelve en forma compacta. Los enteros sin `.0` para no gastar
    # tokens ni invitar a confusión sobre el formato de respuesta.
    if isinstance(resultado, float) and resultado.is_integer():
        return str(int(resultado))
    if isinstance(resultado, float):
        return f"{resultado:.10g}"
    return str(resultado)


# ===================================================================
# 2. read_document — secciones de documentos en memoria
# ===================================================================


def read_document(doc_id: str, section: str | None = None) -> str:
    """Devuelve una sección de un documento sintético.

    Sin `section`, lista las secciones disponibles en vez de volcar el
    documento completo: un volcado se comería el presupuesto de tokens y
    dejaría al agente sin energía para razonar.
    """
    if doc_id not in bm.DOCUMENTS:
        raise ToolError(
            f"No existe el documento '{doc_id}'. "
            f"Disponibles: {', '.join(sorted(bm.DOCUMENTS))}."
        )

    documento = bm.DOCUMENTS[doc_id]

    if section is None or not str(section).strip():
        return (
            f"{doc_id} — {bm.DOCUMENT_TITLES[doc_id]}\n"
            f"Secciones disponibles: {', '.join(sorted(documento))}.\n"
            f"Vuelve a llamar indicando una sección."
        )

    seccion = str(section).strip()
    if seccion not in documento:
        raise ToolError(
            f"La sección '{seccion}' no existe en {doc_id}. "
            f"Secciones: {', '.join(sorted(documento))}."
        )

    return documento[seccion]


# ===================================================================
# 3. query_data — filtrado, agrupación y agregación declarativos
# ===================================================================

_COMPARADORES: dict[str, Callable[[pd.Series, Any], pd.Series]] = {
    "==": lambda s, v: s == v,
    "!=": lambda s, v: s != v,
    ">": lambda s, v: s > v,
    ">=": lambda s, v: s >= v,
    "<": lambda s, v: s < v,
    "<=": lambda s, v: s <= v,
}

_AGREGACIONES: tuple[str, ...] = (
    "sum",
    "mean",
    "count",
    "min",
    "max",
    "median",
    "std",
    "nunique",
)

MAX_ROWS_RETURNED = 40


@dataclass(frozen=True)
class Filter:
    column: str
    op: str
    value: Any


def _aplicar_filtros(
    df: pd.DataFrame, filtros: list[dict[str, Any]]
) -> pd.DataFrame:
    for i, f in enumerate(filtros):
        if not isinstance(f, dict):
            raise ToolError(
                f"El filtro {i} debe ser un objeto con 'column', 'op' y 'value'."
            )
        faltantes = {"column", "op", "value"} - set(f)
        if faltantes:
            raise ToolError(
                f"Al filtro {i} le faltan las claves: {', '.join(sorted(faltantes))}."
            )

        columna, op, valor = f["column"], f["op"], f["value"]

        if columna not in df.columns:
            raise ToolError(
                f"La columna '{columna}' no existe. "
                f"Columnas: {', '.join(df.columns)}."
            )

        serie = df[columna]

        if op == "in":
            if not isinstance(valor, (list, tuple)):
                raise ToolError("El operador 'in' requiere una lista de valores.")
            df = df[serie.isin(list(valor))]
            continue

        if op == "contains":
            df = df[
                serie.astype(str).str.contains(str(valor), case=False, regex=False)
            ]
            continue

        if op not in _COMPARADORES:
            raise ToolError(
                f"Operador no permitido: '{op}'. Disponibles: "
                f"{', '.join(list(_COMPARADORES) + ['in', 'contains'])}."
            )

        try:
            df = df[_COMPARADORES[op](serie, valor)]
        except TypeError:
            raise ToolError(
                f"No se puede comparar la columna '{columna}' "
                f"(tipo {serie.dtype}) con {valor!r} usando '{op}'."
            ) from None

    return df


def _renderizar(df: pd.DataFrame, total_filas: int) -> str:
    """Tabla compacta. Separador ` | ` y sin índice, para gastar pocos
    tokens: cada token de más se descuenta del presupuesto del agente."""
    if df.empty:
        return "0 filas."

    recortado = df.head(MAX_ROWS_RETURNED)
    columnas = list(recortado.columns)

    lineas = [" | ".join(columnas)]
    for _, fila in recortado.iterrows():
        celdas = []
        for v in fila.tolist():
            if isinstance(v, float):
                celdas.append(f"{v:.4f}".rstrip("0").rstrip("."))
            else:
                celdas.append(str(v))
        lineas.append(" | ".join(celdas))

    salida = "\n".join(lineas)
    if total_filas > MAX_ROWS_RETURNED:
        salida += (
            f"\n... {total_filas - MAX_ROWS_RETURNED} filas más "
            f"(se muestran {MAX_ROWS_RETURNED} de {total_filas}). "
            f"Agrupa o filtra para reducir el resultado."
        )
    return salida


def query_data(
    dataset_id: str,
    filters: list[dict[str, Any]] | None = None,
    group_by: list[str] | None = None,
    aggregations: list[dict[str, str]] | None = None,
    sort_by: str | None = None,
    descending: bool = False,
    limit: int | None = None,
) -> str:
    """Consulta un dataset con filtros, agrupación y agregación.

    Interfaz DECLARATIVA a propósito: el agente describe qué quiere y la
    herramienta construye la operación. No se evalúa ninguna expresión de
    Pandas generada por el modelo.

    Sin `aggregations` y sin `group_by`, devuelve las filas filtradas.
    """
    datasets = bm.load_datasets()
    if dataset_id not in datasets:
        raise ToolError(
            f"No existe el dataset '{dataset_id}'. "
            f"Disponibles: {', '.join(sorted(datasets))}."
        )

    # Copia: las herramientas son de solo lectura y no deben mutar la
    # fuente compartida entre las 1,200 ejecuciones.
    df = datasets[dataset_id].copy()

    if filters:
        df = _aplicar_filtros(df, filters)

    if df.empty and not aggregations:
        return "0 filas tras aplicar los filtros."

    # -- validación de columnas de agrupación ---------------------
    group_by = [c for c in (group_by or []) if str(c).strip()]
    for columna in group_by:
        if columna not in df.columns:
            raise ToolError(
                f"La columna de agrupación '{columna}' no existe. "
                f"Columnas: {', '.join(df.columns)}."
            )

    # -- validación de agregaciones -------------------------------
    especificaciones: list[tuple[str, str]] = []
    for i, a in enumerate(aggregations or []):
        if not isinstance(a, dict) or "column" not in a or "func" not in a:
            raise ToolError(
                f"La agregación {i} debe ser un objeto con 'column' y 'func'."
            )
        columna, func = a["column"], a["func"]
        if func not in _AGREGACIONES:
            raise ToolError(
                f"Agregación no permitida: '{func}'. "
                f"Disponibles: {', '.join(_AGREGACIONES)}."
            )
        if columna not in df.columns:
            raise ToolError(
                f"La columna '{columna}' no existe. "
                f"Columnas: {', '.join(df.columns)}."
            )
        especificaciones.append((columna, func))

    # -- caso 1: agregación sin agrupación ------------------------
    if especificaciones and not group_by:
        partes = []
        for columna, func in especificaciones:
            valor = getattr(df[columna], func)()
            if isinstance(valor, float):
                partes.append(f"{func}({columna}) = {valor:.4f}".rstrip("0").rstrip("."))
            else:
                partes.append(f"{func}({columna}) = {valor}")
        return f"{len(df)} filas. " + "; ".join(partes)

    # -- caso 2: agregación con agrupación ------------------------
    if especificaciones and group_by:
        agrupado = df.groupby(group_by, as_index=False, dropna=False).agg(
            **{
                f"{func}_{columna}": pd.NamedAgg(column=columna, aggfunc=func)
                for columna, func in especificaciones
            }
        )
        resultado = agrupado

    # -- caso 3: sin agregación -----------------------------------
    elif group_by:
        resultado = df.groupby(group_by, as_index=False, dropna=False).size()
        resultado = resultado.rename(columns={"size": "n_filas"})
    else:
        resultado = df

    # -- ordenamiento y tope --------------------------------------
    if sort_by:
        if sort_by not in resultado.columns:
            raise ToolError(
                f"No se puede ordenar por '{sort_by}': no está en el "
                f"resultado. Columnas disponibles: "
                f"{', '.join(resultado.columns)}."
            )
        resultado = resultado.sort_values(sort_by, ascending=not descending)

    total = len(resultado)
    if limit is not None:
        if not isinstance(limit, int) or limit < 1:
            raise ToolError(f"'limit' debe ser un entero positivo, es {limit!r}.")
        resultado = resultado.head(limit)
        total = len(resultado)

    return _renderizar(resultado, total)


# ===================================================================
# ESQUEMAS PARA FUNCTION CALLING
# ===================================================================
# Forma VERIFICADA contra la Responses API de gpt-6-luna el 2026-12-10:
# los items de `tools` son planos — {"type": "function", "name": ...,
# "description": ..., "parameters": {...}} — y NO anidan bajo "function".

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "calculator",
        "description": (
            "Evalúa una expresión aritmética y devuelve el resultado. "
            "Admite + - * / // % ** y las funciones abs, round, min, max, "
            "sum, sqrt, floor, ceil, log, log10, exp. "
            "No uses separador de miles: escribe 1234.56, no 1,234.56."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Expresión aritmética, por ejemplo '47*128.50 + 23*215'.",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "read_document",
        "description": (
            "Lee una sección de un documento. Llama sin 'section' para "
            "listar las secciones disponibles del documento."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "Identificador del documento, por ejemplo 'POL-VIA-2026'.",
                },
                "section": {
                    "type": "string",
                    "description": "Nombre de la sección. Omítelo para listar las secciones.",
                },
            },
            "required": ["doc_id"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "query_data",
        "description": (
            "Consulta un dataset tabular con filtros, agrupación y "
            "agregación. Devuelve una tabla compacta. Sin agregaciones ni "
            "agrupación, devuelve las filas filtradas."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "dataset_id": {
                    "type": "string",
                    "description": "Identificador del dataset, por ejemplo 'envios'.",
                },
                "filters": {
                    "type": "array",
                    "description": "Filtros aplicados en orden (AND).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "column": {"type": "string"},
                            "op": {
                                "type": "string",
                                "enum": ["==", "!=", ">", ">=", "<", "<=", "in", "contains"],
                            },
                            "value": {
                                "description": "Valor de comparación. Lista para el operador 'in'."
                            },
                        },
                        "required": ["column", "op", "value"],
                        "additionalProperties": False,
                    },
                },
                "group_by": {
                    "type": "array",
                    "description": "Columnas por las que agrupar.",
                    "items": {"type": "string"},
                },
                "aggregations": {
                    "type": "array",
                    "description": "Agregaciones a calcular.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "column": {"type": "string"},
                            "func": {
                                "type": "string",
                                "enum": list(_AGREGACIONES),
                            },
                        },
                        "required": ["column", "func"],
                        "additionalProperties": False,
                    },
                },
                "sort_by": {
                    "type": "string",
                    "description": (
                        "Columna del RESULTADO por la que ordenar. Tras agregar, "
                        "las columnas se llaman 'func_columna', por ejemplo 'sum_ingreso'."
                    ),
                },
                "descending": {"type": "boolean"},
                "limit": {"type": "integer", "description": "Máximo de filas a devolver."},
            },
            "required": ["dataset_id"],
            "additionalProperties": False,
        },
    },
]


# ===================================================================
# REGISTRO Y DESPACHO
# ===================================================================

TOOL_FUNCTIONS: dict[str, Callable[..., str]] = {
    "calculator": calculator,
    "read_document": read_document,
    "query_data": query_data,
}


class ToolRegistry:
    """Despacha llamadas a herramientas y emite los eventos de la TUI.

    El indicador de herramientas usadas del combate se alimenta de los
    eventos que emite este despachador: no hay otra vía por la que una
    herramienta pueda ejecutarse sin quedar registrada.
    """

    def __init__(self, bus: EventBus | None = None) -> None:
        self.bus = bus
        self.call_count: dict[str, int] = {}

    @property
    def schemas(self) -> list[dict[str, Any]]:
        """Esquemas para pasar a la API. Los tres agentes con herramientas
        reciben exactamente los mismos (condición 4)."""
        return TOOL_SCHEMAS

    def call(self, tool_name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Ejecuta una herramienta.

        Devuelve `(resultado, ok)`. Cuando `ok` es False el resultado es el
        mensaje de error, que se devuelve al agente como observación para
        que pueda corregirse: equivocarse al usar una herramienta es parte
        del comportamiento que se está midiendo, no una excusa para abortar.
        """
        if self.bus is not None:
            self.bus.emit(
                EventType.TOOL_CALL_STARTED,
                tool_name=tool_name,
                tool_args=_resumir_args(arguments),
            )

        self.call_count[tool_name] = self.call_count.get(tool_name, 0) + 1

        funcion = TOOL_FUNCTIONS.get(tool_name)
        if funcion is None:
            resultado = (
                f"No existe la herramienta '{tool_name}'. "
                f"Disponibles: {', '.join(sorted(TOOL_FUNCTIONS))}."
            )
            ok = False
        else:
            try:
                resultado = funcion(**arguments)
                ok = True
            except ToolError as exc:
                resultado = f"Error: {exc}"
                ok = False
            except TypeError as exc:
                resultado = f"Error: argumentos inválidos para '{tool_name}': {exc}"
                ok = False
            except Exception as exc:  # defensa: un bug no debe tumbar el combate
                resultado = f"Error inesperado en '{tool_name}': {type(exc).__name__}: {exc}"
                ok = False

        if self.bus is not None:
            self.bus.emit(
                EventType.TOOL_CALL_FINISHED,
                tool_name=tool_name,
                ok=ok,
                tool_result=resultado[:400],
                result_chars=len(resultado),
            )

        return resultado, ok


def _resumir_args(arguments: dict[str, Any]) -> str:
    """Resumen corto de los argumentos, para el registro en vivo de la TUI."""
    partes = []
    for clave, valor in arguments.items():
        texto = str(valor)
        if len(texto) > 60:
            texto = texto[:57] + "..."
        partes.append(f"{clave}={texto}")
    return ", ".join(partes)


if __name__ == "__main__":
    print("Las tres armas del combate\n")
    print("calculator('47*128.50 + 23*215.00 + 9*340.75') =",
          calculator("47*128.50 + 23*215.00 + 9*340.75"))
    print()
    print("read_document('POL-VIA-2026') ->")
    print("  " + read_document("POL-VIA-2026").replace("\n", "\n  "))
    print()
    print("query_data('ventas_sucursales', group_by=['sucursal'], "
          "aggregations=[{'column':'ingreso','func':'sum'}], "
          "sort_by='sum_ingreso', descending=True, limit=3) ->")
    print(
        query_data(
            "ventas_sucursales",
            group_by=["sucursal"],
            aggregations=[{"column": "ingreso", "func": "sum"}],
            sort_by="sum_ingreso",
            descending=True,
            limit=3,
        )
    )
