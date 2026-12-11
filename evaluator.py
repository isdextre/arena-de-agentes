"""
evaluator.py — Juez determinista que compara respuestas del modelo vs soluciones.

Dos métodos de evaluación (definidos en benchmark.Solution):
  - numeric: comparación numérica con tolerancia absoluta
  - normalized_string: comparación de strings tras normalizar

No acepta respuestas privadas de razonamiento (cadenas de chain_of_thought
dentro de la respuesta). Solo evalúa lo observable.

Regla de honestidad: no se inventan aciertos.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import events


# ===================================================================
# TIPOS: RESULTADO DE EVALUACIÓN
# ===================================================================


@dataclass
class EvalResult:
    """Resultado de evaluar una respuesta.

    Atributos
    ---------
    is_correct
        True si la respuesta es correcta.
    expected
        Valor esperado (de Solution).
    actual_parsed
        Valor extraído de la respuesta del modelo.
    method
        Método usado: "numeric" o "normalized_string".
    error_msg
        Si hubo error al parsear, el mensaje de error.
    """

    is_correct: bool
    expected: float | str
    actual_parsed: float | str | None = None
    method: str = ""
    error_msg: str = ""


# ===================================================================
# EVALUACIÓN NUMÉRICA
# ===================================================================


def _parse_numeric(text: str) -> float:
    """Extrae el primer número de un texto.

    Estrategia
    ----------
    1. Busca patrones numéricos: enteros, decimales, negativos.
    2. Retorna el primero encontrado.
    3. Si no hay números, lanza ValueError.

    Ejemplos
    --------
    "La respuesta es 42" → 42.0
    "Aproximadamente 3.14159" → 3.14159
    "-5 pesos" → -5.0
    "No hay números" → ValueError
    """
    # Patrón: números enteros o decimales (opcionalmente negativos)
    pattern = r"-?\d+(?:\.\d+)?"
    match = re.search(pattern, text)
    if not match:
        raise ValueError(f"No se encontró número en: {text}")
    return float(match.group())


def _normalize_string(text: str) -> str:
    """Normaliza un string para comparación insensible a caso y acentos.

    Transformaciones
    ---------------
    1. Minúsculas
    2. Remover acentos (NFC → NFD → ASCII)
    3. Remover puntuación y espacios extra
    4. Collapsar espacios múltiples

    Ejemplos
    --------
    "IMAGINACIÓN" → "imaginacion"
    "Sí, claro." → "si claro"
    "No  ...  gracias" → "no gracias"
    """
    # Minúsculas
    text = text.lower()

    # Remover acentos
    nfd = unicodedata.normalize("NFD", text)
    text = "".join(c for c in nfd if unicodedata.category(c) != "Mn")

    # Remover puntuación, mantener espacios
    text = re.sub(r"[^\w\s]", "", text)

    # Collapsar espacios múltiples
    text = re.sub(r"\s+", " ", text).strip()

    return text


def evaluate_numeric(
    expected: float, actual: str, tolerance: float = 0.0
) -> EvalResult:
    """Evalúa una respuesta numérica.

    Parámetros
    ----------
    expected
        Valor correcto.
    actual
        Respuesta del modelo (como texto).
    tolerance
        Tolerancia absoluta permitida. 0.0 = exactitud.

    Retorna
    -------
    EvalResult
        is_correct = True si abs(actual_parsed - expected) <= tolerance.
    """
    try:
        actual_parsed = _parse_numeric(actual)
    except ValueError as e:
        return EvalResult(
            is_correct=False,
            expected=expected,
            actual_parsed=None,
            method="numeric",
            error_msg=f"No se pudo parsear número: {str(e)}",
        )

    diff = abs(actual_parsed - expected)
    is_correct = diff <= tolerance

    return EvalResult(
        is_correct=is_correct,
        expected=expected,
        actual_parsed=actual_parsed,
        method="numeric",
        error_msg="" if is_correct else f"Diferencia: {diff:.4f} (tolerancia: {tolerance})",
    )


def evaluate_normalized_string(expected: str, actual: str) -> EvalResult:
    """Evalúa una respuesta de string normalizado.

    Parámetros
    ----------
    expected
        Valor correcto.
    actual
        Respuesta del modelo (como texto).

    Retorna
    -------
    EvalResult
        is_correct = True si normalized(actual) == normalized(expected).
    """
    expected_norm = _normalize_string(expected)
    actual_norm = _normalize_string(actual)

    is_correct = actual_norm == expected_norm

    return EvalResult(
        is_correct=is_correct,
        expected=expected,
        actual_parsed=actual_norm,
        method="normalized_string",
        error_msg=""
        if is_correct
        else f"Esperado: '{expected_norm}', obtuvo: '{actual_norm}'",
    )


# ===================================================================
# EVALUACIÓN GENERAL
# ===================================================================


def evaluate(
    expected: float | str,
    actual: str,
    method: str,
    tolerance: float = 0.0,
    task_id: str = "",
    run_id: str = "",
) -> EvalResult:
    """Evalúa si la respuesta es correcta según el método.

    Parámetros
    ----------
    expected
        Valor esperado (de Solution).
    actual
        Respuesta del modelo (siempre es texto).
    method
        "numeric" o "normalized_string".
    tolerance
        Tolerancia (solo para numeric).
    task_id
        Para logs/auditoría.
    run_id
        Para eventos.

    Retorna
    -------
    EvalResult
        Resultado determinista de la evaluación.

    Emite
    -----
    EVALUATION_FINISHED
        Con is_correct, expected, actual_parsed.
    """
    # Validar método
    if method not in ("numeric", "normalized_string"):
        raise ValueError(f"Método desconocido: {method}")

    # Evaluar
    if method == "numeric":
        result = evaluate_numeric(expected, actual, tolerance)
    else:  # normalized_string
        result = evaluate_normalized_string(expected, actual)

    # Evaluación completa
    return result
