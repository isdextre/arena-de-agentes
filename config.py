"""
config.py — las reglas del combate, en un solo lugar.

Todo número que gobierne el experimento vive aquí: límites, precios, regla
de decisión estadística y paleta. Ningún otro módulo define constantes de
negocio por su cuenta.

Precios consultados el 2026-12-10. Si cambian, se cambian aquí y se deja
registro en PRICING_CONSULTED_ON.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets"

RESULTS_DIR.mkdir(exist_ok=True)


# ===================================================================
# CONDICIÓN 1 — EL CEREBRO
# ===================================================================
# El mismo modelo para los cuatro competidores y para los tres roles del
# multiagente. Es lo que permite atribuir cualquier diferencia a la
# arquitectura y no al modelo.

MODEL = os.getenv("ARENA_MODEL", "gpt-6-luna")

# El runner verifica con client.models.list() que MODEL exista en la cuenta
# ANTES de gastar un token. Si no está, falla con mensaje explícito.
# NUNCA se sustituye el modelo en silencio.
VERIFY_MODEL_EXISTS = True


# ===================================================================
# CONDICIÓN 2 — EL TEMPERAMENTO
# ===================================================================

REASONING_EFFORT = "low"

# VERIFICADO CONTRA LA API REAL el 2026-12-10 con gpt-6-luna:
#
#     client.responses.create(..., temperature=0.0)
#     -> BadRequestError 400
#        "Unsupported parameter: 'temperature' is not supported with this model."
#
# La condición 2 del combate dice: omitir `temperature` si es incompatible
# y DEJARLO REGISTRADO. Queda registrado aquí y se reporta en el acta de
# cada ejecución. No es una suposición: se probó.
TEMPERATURE: float | None = None
TEMPERATURE_SUPPORTED = False
TEMPERATURE_OMISSION_NOTE = (
    "temperature omitido: gpt-6-luna lo rechaza con BadRequestError 400 "
    "('Unsupported parameter'). Verificado contra la API el 2026-12-10. "
    "El control del temperamento queda en reasoning effort = low."
)


# ===================================================================
# CONDICIONES 5, 6, 7 — LOS LÍMITES POR EJECUCIÓN
# ===================================================================
# Son TECHOS GLOBALES POR EJECUCIÓN, no cuotas por rol. El multiagente
# reparte estos mismos números entre planificador, ejecutor y verificador:
# no recibe tres presupuestos.

MAX_LLM_CALLS = 15        # condición 5 — golpes
MAX_TOKENS = 8_000        # condición 6 — energía
MAX_SECONDS = 120.0       # condición 7 — round


# ===================================================================
# PRECIOS Y PRESUPUESTO EN DÓLARES
# ===================================================================

PRICING_CONSULTED_ON = "2026-12-10"

# USD por millón de tokens.
PRICE_INPUT_PER_M = 0.10
PRICE_CACHED_INPUT_PER_M = 0.01
PRICE_OUTPUT_PER_M = 0.50

# HUECO CONOCIDO, declarado a propósito.
#
# El sondeo real del 2026-12-10 reveló que gpt-6-luna reporta un campo
# `usage.input_tokens_details.cache_write_tokens`, con desglose por TTL
# (ttl_12h_tokens, ttl_30m_tokens). Es una dimensión de precio que NO
# está en la tabla de precios que tenemos (entrada / entrada cacheada /
# salida).
#
# En los sondeos dio 0. El modelo de costo de este proyecto NO la cobra,
# porque inventar un precio sería peor que declarar el hueco. Si en el
# benchmark aparecen valores distintos de cero, el costo reportado será
# una COTA INFERIOR y hay que decirlo así.
#
# `llm_client.py` registra el valor observado para poder auditarlo.
PRICE_CACHE_WRITE_PER_M: float | None = None
CACHE_WRITE_PRICING_UNKNOWN = True

# Mapeo VERIFICADO del objeto `usage` de la Responses API de gpt-6-luna
# (sondeo del 2026-12-10). Escrito aquí para que `llm_client.py` lea los
# campos reales y no unos inventados:
#
#   usage.input_tokens                                  -> entrada total
#   usage.input_tokens_details.cached_tokens            -> subconjunto cacheado
#   usage.input_tokens_details.cache_write_tokens       -> escritura de caché
#   usage.output_tokens                                 -> salida total
#   usage.output_tokens_details.reasoning_tokens        -> razonamiento
#   usage.total_tokens                                  -> input + output
#
# CONFIRMADO empíricamente: total_tokens == input_tokens + output_tokens,
# y reasoning_tokens está DENTRO de output_tokens (se observó 46 de 56).
# No se suman por separado en ningún cálculo.
USAGE_FIELD_MAP: dict[str, str] = {
    "input_tokens": "input_tokens",
    "cached_input_tokens": "input_tokens_details.cached_tokens",
    "cache_write_tokens": "input_tokens_details.cache_write_tokens",
    "output_tokens": "output_tokens",
    "reasoning_tokens": "output_tokens_details.reasoning_tokens",
    "total_tokens": "total_tokens",
}

TOTAL_CREDIT_USD = 5.00
SPEND_CAP_USD = float(os.getenv("ARENA_SPEND_CAP_USD", "4.00"))

# Umbral de aviso: el runner advierte al cruzarlo, pero no detiene nada.
SPEND_WARN_FRACTION = 0.80

LEDGER_PATH = RESULTS_DIR / "spend_ledger.json"


def call_cost_usd(
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
) -> float:
    """Costo en USD de una llamada.

    IMPORTANTE — los tokens de razonamiento ya vienen DENTRO de
    `output_tokens`. No se suman por separado: hacerlo duplicaría el costo
    reportado.

    `cached_input_tokens` es el subconjunto de `input_tokens` que se sirvió
    desde caché; se descuenta del tramo a precio pleno y se cobra a precio
    de caché.
    """
    if cached_input_tokens > input_tokens:
        raise ValueError(
            f"cached_input_tokens ({cached_input_tokens}) no puede exceder "
            f"input_tokens ({input_tokens}): la caché es un subconjunto de la entrada."
        )

    sin_cache = input_tokens - cached_input_tokens
    return (
        sin_cache * PRICE_INPUT_PER_M
        + cached_input_tokens * PRICE_CACHED_INPUT_PER_M
        + output_tokens * PRICE_OUTPUT_PER_M
    ) / 1_000_000


# ===================================================================
# LOS CUATRO COMPETIDORES
# ===================================================================


class Architecture(str, Enum):
    """Los cuatro competidores. `str` para que serialice a JSON directo."""

    BASELINE = "baseline"
    REACT = "react"
    PLAN_EXECUTE = "plan_execute"
    MULTIAGENT = "multiagent"


ARCHITECTURE_LABELS: dict[str, str] = {
    Architecture.BASELINE: "Baseline",
    Architecture.REACT: "ReAct",
    Architecture.PLAN_EXECUTE: "Plan-and-Execute",
    Architecture.MULTIAGENT: "Multiagente",
}

ARCHITECTURE_TAGLINES: dict[str, str] = {
    Architecture.BASELINE: "Un solo golpe. Sin herramientas.",
    Architecture.REACT: "Piensa, actúa, observa. Y otra vez.",
    Architecture.PLAN_EXECUTE: "Primero el plan. Después, sin mirar atrás.",
    Architecture.MULTIAGENT: "Tres roles, un solo presupuesto.",
}

# Condición 4 — armas. Baseline pelea sin herramientas: es el control.
ARCHITECTURES_WITH_TOOLS: frozenset[str] = frozenset(
    {Architecture.REACT, Architecture.PLAN_EXECUTE, Architecture.MULTIAGENT}
)

# Los tres roles del multiagente. Comparten UN presupuesto.
class Role(str, Enum):
    PLANNER = "planner"
    EXECUTOR = "executor"
    VERIFIER = "verifier"


ROLE_LABELS: dict[str, str] = {
    Role.PLANNER: "Planificador",
    Role.EXECUTOR: "Ejecutor",
    Role.VERIFIER: "Verificador",
}


# ===================================================================
# HERRAMIENTAS (condición 4)
# ===================================================================

TOOL_NAMES: tuple[str, ...] = ("calculator", "read_document", "query_data")

TOOL_LABELS: dict[str, str] = {
    "calculator": "Calculadora",
    "read_document": "Lector",
    "query_data": "Consulta",
}

# Iconos para la TUI. Unicode conservador: se eligieron caracteres que
# renderizan en la consola de Windows y en la terminal integrada de VS Code
# sin depender de una fuente con emoji a color.
TOOL_ICONS: dict[str, str] = {
    "calculator": "±",
    "read_document": "¶",
    "query_data": "§",
}


# ===================================================================
# MOTIVOS DE FINALIZACIÓN
# ===================================================================
# Regla de honestidad: no se oculta ninguna ejecución fallida. Toda
# ejecución termina con exactamente uno de estos motivos, y se reporta.


class Termination(str, Enum):
    SUCCESS = "success"
    INCORRECT_ANSWER = "incorrect_answer"
    MAX_CALLS = "max_calls"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"
    TIMEOUT = "timeout"
    TOOL_ERROR = "tool_error"
    API_ERROR = "api_error"
    INVALID_RESPONSE = "invalid_response"
    SPEND_CAP_REACHED = "spend_cap_reached"


TERMINATION_LABELS: dict[str, str] = {
    Termination.SUCCESS: "Victoria",
    Termination.INCORRECT_ANSWER: "Respuesta incorrecta",
    Termination.MAX_CALLS: "Sin golpes",
    Termination.TOKEN_BUDGET_EXCEEDED: "Sin energía",
    Termination.TIMEOUT: "Fin del round",
    Termination.TOOL_ERROR: "Arma trabada",
    Termination.API_ERROR: "Error de API",
    Termination.INVALID_RESPONSE: "Respuesta ilegible",
    Termination.SPEND_CAP_REACHED: "Tope de gasto",
}

# Solo SUCCESS cuenta como acierto. Todo lo demás es fallo, y el motivo se
# conserva para el análisis por tipo de falla.
TERMINATION_IS_CORRECT: frozenset[str] = frozenset({Termination.SUCCESS})


# ===================================================================
# MODOS DE FUNCIONAMIENTO
# ===================================================================


class Mode(str, Enum):
    LIVE = "live"            # un combate con llamadas reales a la API
    REPLAY = "replay"        # reproduce eventos guardados, sin consumir crédito
    BENCHMARK = "benchmark"  # el experimento estadístico completo
    PILOT = "pilot"          # prueba pequeña antes del benchmark


MODE_LABELS: dict[str, str] = {
    Mode.LIVE: "LIVE",
    Mode.REPLAY: "REPLAY",
    Mode.BENCHMARK: "BENCHMARK",
    Mode.PILOT: "PILOT",
}

MODE_DESCRIPTIONS: dict[str, str] = {
    Mode.LIVE: "Un combate, llamadas reales. Consume crédito.",
    Mode.REPLAY: "Reproduce un combate guardado. No consume crédito.",
    Mode.BENCHMARK: "1,200 ejecuciones. El experimento completo.",
    Mode.PILOT: "Muestra pequeña para validar el pipeline.",
}

# Modos que hacen llamadas reales a la API. Los demás no pueden gastar.
MODES_THAT_SPEND: frozenset[str] = frozenset(
    {Mode.LIVE, Mode.BENCHMARK, Mode.PILOT}
)


# ===================================================================
# DISEÑO DEL BENCHMARK
# ===================================================================

N_TASKS = 30
N_REPETITIONS = 10
N_ARCHITECTURES = 4

# 30 x 10 x 4 = 1,200 ejecuciones.
# NO son 1,200 llamadas: cada ejecución hace entre 1 y MAX_LLM_CALLS.
# Estimación ~4,800 llamadas y USD 1.50–3.00.
N_RUNS_FULL = N_TASKS * N_REPETITIONS * N_ARCHITECTURES

# PILOT: una repetición sobre un subconjunto, para validar el pipeline.
PILOT_N_TASKS = 5
PILOT_N_REPETITIONS = 1
N_RUNS_PILOT = PILOT_N_TASKS * PILOT_N_REPETITIONS * N_ARCHITECTURES

# Semilla del DISEÑO (orden de arquitecturas dentro de cada bloque
# tarea-repetición). Hace reproducible el diseño experimental.
# NO promete determinismo del LLM: eso no está en nuestras manos y no se
# va a afirmar.
DESIGN_SEED = 20261210


# ===================================================================
# REGLA DE DECISIÓN — PRE-REGISTRADA
# ===================================================================
# Se fija ANTES de ver los resultados. No se ajusta después.

ALPHA = 0.05
MULTIPLE_COMPARISON_CORRECTION = "holm"

# Diferencia de riesgo mínima para declarar superioridad, en puntos
# porcentuales. Una diferencia significativa pero diminuta no es una
# diferencia que importe.
MIN_RISK_DIFFERENCE_PP = 5.0

BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_CLUSTER_BY = "task_id"  # las 1,200 ejecuciones NO son independientes

DECISION_RULE_TEXT = (
    "Una arquitectura A se declara mejor que B solo si la comparación "
    f"pareada es significativa tras corrección de Holm (alfa {ALPHA}) Y la "
    f"diferencia de riesgo es >= {MIN_RISK_DIFFERENCE_PP:.0f} puntos "
    "porcentuales. Si se cumple solo una de las dos condiciones, se reporta "
    "NO CONCLUYENTE. No se declara ganador universal: el veredicto se "
    "reporta por dimensión."
)

# Advertencia que debe acompañar toda comparación contra Baseline.
BASELINE_CAVEAT = (
    "Baseline no tiene herramientas. La comparación Baseline vs agentes mide "
    "el efecto CONJUNTO de herramientas + orquestación, no el de la "
    "arquitectura por sí sola."
)


# ===================================================================
# IDENTIDAD VISUAL
# ===================================================================


@dataclass(frozen=True)
class Palette:
    """Paleta de la Arena. Única fuente de verdad para la TUI."""

    crema: str = "#F4EFE5"
    coral: str = "#F17B50"
    carbon: str = "#33312D"
    azul: str = "#7796AE"
    oliva: str = "#92996D"
    rosado: str = "#EDB5B8"


PALETTE = Palette()

# Color asignado a cada competidor, estable en toda la aplicación: el
# público debe poder reconocer al peleador por su color sin leer la leyenda.
ARCHITECTURE_COLORS: dict[str, str] = {
    Architecture.BASELINE: PALETTE.azul,
    Architecture.REACT: PALETTE.coral,
    Architecture.PLAN_EXECUTE: PALETTE.oliva,
    Architecture.MULTIAGENT: PALETTE.rosado,
}

# Semántica de los medidores de combate.
METER_COLORS: dict[str, str] = {
    "energy_ok": PALETTE.oliva,       # tokens holgados
    "energy_warn": PALETTE.coral,     # tokens al límite
    "punches": PALETTE.azul,          # llamadas al LLM
    "timer": PALETTE.rosado,          # cronómetro
    "spent": PALETTE.carbon,          # consumido
}

# Fracción de presupuesto restante bajo la cual el medidor pasa a alarma.
METER_WARN_THRESHOLD = 0.25


# ===================================================================
# VALIDACIÓN DE COHERENCIA
# ===================================================================


def validate() -> None:
    """Chequea que la configuración sea internamente coherente.

    Se llama al arrancar `arena.py`. Es preferible fallar aquí, con un
    mensaje claro, que descubrir a mitad del benchmark que el tope de gasto
    superaba el crédito disponible.
    """
    problemas: list[str] = []

    if SPEND_CAP_USD > TOTAL_CREDIT_USD:
        problemas.append(
            f"SPEND_CAP_USD ({SPEND_CAP_USD}) excede TOTAL_CREDIT_USD "
            f"({TOTAL_CREDIT_USD}): el tope no protegería nada."
        )
    if SPEND_CAP_USD <= 0:
        problemas.append(f"SPEND_CAP_USD debe ser positivo, es {SPEND_CAP_USD}.")
    if MAX_LLM_CALLS < 1:
        problemas.append("MAX_LLM_CALLS debe ser al menos 1.")
    if MAX_TOKENS < 1:
        problemas.append("MAX_TOKENS debe ser positivo.")
    if MAX_SECONDS <= 0:
        problemas.append("MAX_SECONDS debe ser positivo.")
    if not 0 < ALPHA < 1:
        problemas.append(f"ALPHA debe estar en (0,1), es {ALPHA}.")
    if MIN_RISK_DIFFERENCE_PP < 0:
        problemas.append("MIN_RISK_DIFFERENCE_PP no puede ser negativa.")
    if N_RUNS_FULL != 1200:
        problemas.append(
            f"El diseño declarado da {N_RUNS_FULL} ejecuciones, se esperaban 1200."
        )
    if PRICE_CACHED_INPUT_PER_M > PRICE_INPUT_PER_M:
        problemas.append("La entrada cacheada no puede costar más que la entrada.")

    if problemas:
        raise ValueError(
            "Configuración incoherente:\n  - " + "\n  - ".join(problemas)
        )


def api_key_present() -> bool:
    """¿Hay una clave configurada?

    Devuelve un booleano y nada más. La clave NUNCA se retorna, se imprime
    ni se escribe en un evento: la TUI solo necesita saber si existe para
    habilitar o deshabilitar los modos que gastan crédito.
    """
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return bool(key)


def require_api_key() -> str:
    """Devuelve la clave para construir el cliente, o falla con instrucciones.

    Único punto del código que lee la clave. El valor va directo al
    constructor del cliente de OpenAI y no se guarda en ninguna otra parte.
    """
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "Falta OPENAI_API_KEY.\n"
            "  1. Copy-Item .env.example .env\n"
            "  2. Abre .env y pega tu clave en OPENAI_API_KEY\n"
            "El archivo .env está en .gitignore y no se sube al repositorio."
        )
    return key


if __name__ == "__main__":
    validate()
    print("Configuración coherente.\n")
    print(f"  Modelo                {MODEL}")
    print(f"  Reasoning effort      {REASONING_EFFORT}")
    print(f"  Límites por ejecución {MAX_LLM_CALLS} llamadas / "
          f"{MAX_TOKENS:,} tokens / {MAX_SECONDS:.0f} s")
    print(f"  Precios ({PRICING_CONSULTED_ON})  entrada ${PRICE_INPUT_PER_M}/M · "
          f"caché ${PRICE_CACHED_INPUT_PER_M}/M · salida ${PRICE_OUTPUT_PER_M}/M")
    print(f"  Crédito / tope        ${TOTAL_CREDIT_USD:.2f} / ${SPEND_CAP_USD:.2f}")
    print(f"  Diseño                {N_TASKS} tareas x {N_REPETITIONS} rep x "
          f"{N_ARCHITECTURES} arq = {N_RUNS_FULL:,} ejecuciones")
    print(f"  Clave de API          {'presente' if api_key_present() else 'AUSENTE'}")
    print()
    print("Regla de decisión pre-registrada:")
    print(f"  {DECISION_RULE_TEXT}")
