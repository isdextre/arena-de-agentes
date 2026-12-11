"""
events.py — el flujo de eventos del combate.

Por qué existe
--------------
Todo indicador de la TUI se alimenta de eventos REALES emitidos por el
motor: barras de energía, contador de golpes, cronómetro, herramientas
usadas, estados de planificación/ejecución/verificación y el registro en
vivo. Ninguno se inventa ni se simula para que "se vea bien".

Eso obliga a que el motor emita un flujo estructurado desde el diseño, no
como parche al final. Dos consecuencias que valen la pena:

  * La TUI es un CONSUMIDOR del flujo, no una reimplementación del motor.
    Hay un solo motor (regla del proyecto).
  * El modo REPLAY no necesita código aparte: es releer el flujo guardado
    y re-emitirlo respetando los tiempos originales. Cero crédito gastado.

Regla de honestidad, hecha estructural
--------------------------------------
"No mostrar cadenas privadas de razonamiento del modelo: solo acciones
observables, planes explícitos, llamadas a herramientas y estados."

El bus RECHAZA cualquier payload con una clave de razonamiento privado
(`reasoning`, `thinking`, `chain_of_thought`, ...). No lo filtra en
silencio: lanza. Así el incumplimiento se descubre al escribir el agente,
no en el escenario de PyDay.

Lo que SÍ está permitido, y por qué:
  * `plan`      — un plan explícito es un artefacto observable que la
                  arquitectura Plan-and-Execute produce a propósito.
  * `tool_name`, `tool_args`, `tool_result` — acciones observables.
  * `answer`    — la respuesta final es observable.
  * estados, conteos, tokens, costos y tiempos.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


# ===================================================================
# TIPOS DE EVENTO
# ===================================================================


class EventType(str, Enum):
    """Catálogo cerrado de eventos. Si la TUI necesita mostrar algo nuevo,
    se agrega aquí primero: no hay eventos ad hoc."""

    # --- ciclo de vida de una ejecución -------------------------
    RUN_STARTED = "run_started"
    RUN_FINISHED = "run_finished"

    # --- llamadas al LLM (condición 5: los golpes) --------------
    LLM_CALL_STARTED = "llm_call_started"
    LLM_CALL_FINISHED = "llm_call_finished"

    # --- herramientas (condición 4: las armas) ------------------
    TOOL_CALL_STARTED = "tool_call_started"
    TOOL_CALL_FINISHED = "tool_call_finished"

    # --- estados de arquitectura --------------------------------
    # Plan-and-Execute emite PLAN_CREATED y luego STEP_*.
    # El multiagente emite ROLE_ENTER / ROLE_EXIT por cada rol.
    PLAN_CREATED = "plan_created"
    STEP_STARTED = "step_started"
    STEP_FINISHED = "step_finished"
    ROLE_ENTER = "role_enter"
    ROLE_EXIT = "role_exit"
    VERIFICATION_PASSED = "verification_passed"
    CORRECTION_REQUESTED = "correction_requested"

    # --- presupuesto (condiciones 5, 6, 7) ----------------------
    BUDGET_UPDATED = "budget_updated"
    BUDGET_EXCEEDED = "budget_exceeded"

    # --- cierre -------------------------------------------------
    ANSWER_SUBMITTED = "answer_submitted"
    EVALUATED = "evaluated"
    TERMINATED = "terminated"

    # --- gasto global en USD ------------------------------------
    SPEND_RECORDED = "spend_recorded"
    SPEND_CAP_REACHED = "spend_cap_reached"

    # --- avisos del motor ---------------------------------------
    NOTICE = "notice"
    ERROR = "error"


# Claves prohibidas en cualquier payload, en cualquier nivel. Son los
# nombres con los que las APIs suelen exponer razonamiento privado.
FORBIDDEN_PAYLOAD_KEYS: frozenset[str] = frozenset(
    {
        "reasoning",
        "reasoning_content",
        "reasoning_text",
        "reasoning_trace",
        "thinking",
        "thought",
        "thoughts",
        "chain_of_thought",
        "cot",
        "internal_monologue",
        "scratchpad",
        "deliberation",
        "hidden",
    }
)

# Clave permitida aunque contenga la palabra "reasoning": es un CONTEO de
# tokens, no el texto del razonamiento. Hace falta para el presupuesto.
ALLOWED_TOKEN_COUNT_KEYS: frozenset[str] = frozenset(
    {"reasoning_tokens"}
)


class ReasoningLeakError(ValueError):
    """Se intentó emitir un evento con razonamiento privado del modelo."""


def _assert_no_reasoning(payload: Any, ruta: str = "payload") -> None:
    """Rechaza razonamiento privado en cualquier nivel de anidamiento."""
    if isinstance(payload, dict):
        for clave, valor in payload.items():
            k = str(clave).lower()
            if k in ALLOWED_TOKEN_COUNT_KEYS:
                if not isinstance(valor, (int, float)) and valor is not None:
                    raise ReasoningLeakError(
                        f"{ruta}.{clave} debe ser un CONTEO de tokens, no texto. "
                        f"Recibido: {type(valor).__name__}."
                    )
                continue
            if k in FORBIDDEN_PAYLOAD_KEYS:
                raise ReasoningLeakError(
                    f"{ruta}.{clave} es una cadena privada de razonamiento. "
                    "La regla del proyecto solo permite acciones observables, "
                    "planes explícitos, llamadas a herramientas y estados."
                )
            _assert_no_reasoning(valor, f"{ruta}.{clave}")
    elif isinstance(payload, (list, tuple)):
        for i, item in enumerate(payload):
            _assert_no_reasoning(item, f"{ruta}[{i}]")


# ===================================================================
# EL EVENTO
# ===================================================================


@dataclass(frozen=True)
class Event:
    """Un hecho observable del combate.

    Atributos
    ---------
    seq     Orden dentro de la ejecución, desde 0. Monótono.
    t       Segundos transcurridos desde el inicio de la ejecución.
            Es lo que permite al REPLAY respetar el ritmo original.
    wall    Marca de tiempo absoluta ISO-8601 en UTC, para el acta.
    type    Uno de EventType.
    run_id  Identificador de la ejecución.
    payload Datos del evento. Sin razonamiento privado (se valida).
    """

    seq: int
    t: float
    wall: str
    type: EventType
    run_id: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["type"] = self.type.value
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Event:
        return cls(
            seq=int(d["seq"]),
            t=float(d["t"]),
            wall=str(d["wall"]),
            type=EventType(d["type"]),
            run_id=str(d["run_id"]),
            payload=dict(d.get("payload", {})),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


Subscriber = Callable[[Event], None]


# ===================================================================
# EL BUS
# ===================================================================


class EventBus:
    """Emite eventos, los guarda y los reparte a quien escuche.

    Seguro para usar desde workers en segundo plano de Textual: `emit` toma
    un lock corto para asignar `seq` y copiar la lista de suscriptores, y
    luego los invoca fuera del lock.

    Los suscriptores deben ser RÁPIDOS y no bloquear. El suscriptor de la
    TUI se limita a encolar un mensaje en la app de Textual; el trabajo de
    render ocurre en el hilo de la interfaz.
    """

    def __init__(
        self,
        run_id: str | None = None,
        sink_path: Path | None = None,
        keep_in_memory: bool = True,
    ) -> None:
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self._t0 = time.monotonic()
        self._seq = 0
        self._lock = threading.Lock()
        self._subscribers: list[Subscriber] = []
        self._events: list[Event] = []
        self._keep_in_memory = keep_in_memory

        self._sink = None
        if sink_path is not None:
            sink_path.parent.mkdir(parents=True, exist_ok=True)
            self._sink = sink_path.open("a", encoding="utf-8")

    # -- suscripción ----------------------------------------------
    def subscribe(self, callback: Subscriber) -> Callable[[], None]:
        """Registra un oyente. Devuelve una función para darse de baja."""
        with self._lock:
            self._subscribers.append(callback)

        def unsubscribe() -> None:
            with self._lock:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return unsubscribe

    # -- emisión --------------------------------------------------
    def emit(self, type: EventType, **payload: Any) -> Event:
        """Registra un hecho y lo reparte.

        Lanza ReasoningLeakError si el payload contiene razonamiento
        privado del modelo. Es deliberado que lance en vez de filtrar: un
        filtrado silencioso dejaría la regla sin enforcement real.
        """
        _assert_no_reasoning(payload)

        with self._lock:
            evento = Event(
                seq=self._seq,
                t=time.monotonic() - self._t0,
                wall=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                type=type,
                run_id=self.run_id,
                payload=payload,
            )
            self._seq += 1
            if self._keep_in_memory:
                self._events.append(evento)
            oyentes = list(self._subscribers)
            sink = self._sink

        if sink is not None:
            sink.write(evento.to_json() + "\n")
            sink.flush()  # el REPLAY debe servir incluso si el proceso muere

        for oyente in oyentes:
            # Un suscriptor roto no debe tumbar el experimento: el motor
            # es lo que importa, la interfaz es accesoria.
            try:
                oyente(evento)
            except Exception:
                pass

        return evento

    # -- lectura --------------------------------------------------
    @property
    def events(self) -> tuple[Event, ...]:
        with self._lock:
            return tuple(self._events)

    def events_of(self, *types: EventType) -> tuple[Event, ...]:
        buscados = set(types)
        return tuple(e for e in self.events if e.type in buscados)

    @property
    def elapsed(self) -> float:
        """Segundos desde que se creó el bus."""
        return time.monotonic() - self._t0

    def close(self) -> None:
        with self._lock:
            if self._sink is not None:
                self._sink.close()
                self._sink = None

    def __enter__(self) -> EventBus:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ===================================================================
# PERSISTENCIA Y REPLAY
# ===================================================================


def write_events(path: Path, events: list[Event] | tuple[Event, ...]) -> None:
    """Guarda eventos como JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for e in events:
            fh.write(e.to_json() + "\n")


def read_events(path: Path) -> list[Event]:
    """Lee un JSONL de eventos.

    Tolera líneas en blanco y una última línea truncada: si el proceso
    murió a mitad de escritura, es mejor reproducir lo que sí se guardó que
    perder el combate entero.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No hay eventos en {path}. "
            f"El modo REPLAY necesita un combate previamente guardado."
        )

    eventos: list[Event] = []
    with path.open("r", encoding="utf-8") as fh:
        for linea in fh:
            linea = linea.strip()
            if not linea:
                continue
            try:
                eventos.append(Event.from_dict(json.loads(linea)))
            except (json.JSONDecodeError, KeyError, ValueError):
                # Línea truncada: se descarta y se sigue.
                continue
    return eventos


def replay(
    events: list[Event],
    speed: float = 1.0,
    max_gap: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[Event]:
    """Re-emite eventos respetando el ritmo original.

    Parámetros
    ----------
    speed    Multiplicador de velocidad. 2.0 reproduce al doble.
    max_gap  Tope en segundos para una pausa entre eventos. Una espera de
             la API de 40 s es fiel al original pero mata la ponencia; se
             recorta sin alterar el ORDEN ni los DATOS, solo el ritmo.
    sleep    Inyectable para que los tests no esperen de verdad.

    Lo que se reproduce son los eventos reales guardados: no se sintetiza
    ninguno. El modo REPLAY no consume crédito porque no llama a la API.
    """
    if speed <= 0:
        raise ValueError(f"speed debe ser positivo, es {speed}")

    anterior: float | None = None
    for evento in events:
        if anterior is not None:
            pausa = min((evento.t - anterior) / speed, max_gap)
            if pausa > 0:
                sleep(pausa)
        anterior = evento.t
        yield evento


# ===================================================================
# RESUMEN PARA LA TUI
# ===================================================================


@dataclass
class CombatState:
    """Estado del combate reconstruido a partir del flujo de eventos.

    La TUI puede usarlo tanto en LIVE (alimentado evento a evento) como en
    REPLAY (alimentado desde el JSONL). El mismo reductor sirve para los
    dos, así que no hay dos verdades posibles sobre lo que pasó.
    """

    run_id: str = ""
    architecture: str = ""
    task_id: str = ""

    # Condición 5 — golpes
    llm_calls: int = 0
    # Condición 6 — energía
    tokens_used: int = 0
    # Condición 7 — round
    elapsed: float = 0.0

    cost_usd: float = 0.0
    tools_used: dict[str, int] = field(default_factory=dict)
    current_role: str | None = None
    current_step: str | None = None
    plan: list[str] = field(default_factory=list)
    corrections_requested: int = 0

    answer: str | None = None
    correct: bool | None = None
    termination: str | None = None
    finished: bool = False

    def apply(self, e: Event) -> CombatState:
        """Aplica un evento. Mutador in place; devuelve self para encadenar."""
        p = e.payload
        self.run_id = e.run_id
        self.elapsed = max(self.elapsed, e.t)

        if e.type is EventType.RUN_STARTED:
            self.architecture = p.get("architecture", "")
            self.task_id = p.get("task_id", "")

        elif e.type is EventType.LLM_CALL_FINISHED:
            self.llm_calls += 1
            self.tokens_used += int(p.get("total_tokens", 0))
            self.cost_usd += float(p.get("cost_usd", 0.0))

        elif e.type is EventType.TOOL_CALL_FINISHED:
            nombre = p.get("tool_name", "?")
            self.tools_used[nombre] = self.tools_used.get(nombre, 0) + 1

        elif e.type is EventType.PLAN_CREATED:
            self.plan = list(p.get("plan", []))

        elif e.type is EventType.ROLE_ENTER:
            self.current_role = p.get("role")
        elif e.type is EventType.ROLE_EXIT:
            self.current_role = None

        elif e.type is EventType.STEP_STARTED:
            self.current_step = p.get("description")
        elif e.type is EventType.STEP_FINISHED:
            self.current_step = None

        elif e.type is EventType.CORRECTION_REQUESTED:
            self.corrections_requested += 1

        elif e.type is EventType.ANSWER_SUBMITTED:
            self.answer = p.get("answer")

        elif e.type is EventType.EVALUATED:
            self.correct = p.get("correct")

        elif e.type is EventType.TERMINATED:
            self.termination = p.get("reason")

        elif e.type is EventType.RUN_FINISHED:
            self.finished = True

        return self

    @classmethod
    def from_events(cls, events: list[Event] | tuple[Event, ...]) -> CombatState:
        estado = cls()
        for e in events:
            estado.apply(e)
        return estado
