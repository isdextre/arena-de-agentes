"""
budget.py — el presupuesto de UNA ejecución.

Condiciones 5, 6 y 7 del combate:
    5. Golpes  — máximo 15 llamadas al LLM
    6. Energía — máximo 8,000 tokens acumulados
    7. Round   — máximo 120 segundos

Son TECHOS GLOBALES POR EJECUCIÓN, no cuotas por rol. El multiagente
recibe UNA instancia de `RunBudget` y la comparten planificador, ejecutor y
verificador. Si el planificador gasta 6,000 tokens, al ejecutor y al
verificador les quedan 2,000 entre los dos. Eso es exactamente lo que se
quiere medir: si repartir el trabajo entre tres roles paga su propio costo.

Qué cuenta como "tokens acumulados"
-----------------------------------
La suma de tokens de entrada MÁS tokens de salida de todas las llamadas de
la ejecución. Decisión consciente y consecuente: en un bucle ReAct la
conversación se reenvía en cada llamada, así que la entrada crece a medida
que avanza el ciclo. Con 8,000 tokens y 15 llamadas disponibles, el techo
muerde antes de lo que sugiere el conteo de golpes.

No es un accidente del diseño: es la restricción que hace interesante la
comparación. Una arquitectura que replantea todo en cada paso paga esa
reflexión en energía.

Los tokens de razonamiento YA están dentro de los de salida. Se registran
aparte solo para reporte, y nunca se suman al total: hacerlo duplicaría el
consumo y el costo.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import config
from config import Termination
from events import EventBus, EventType


class BudgetExceeded(Exception):
    """Se agotó uno de los tres techos de la ejecución.

    Lleva el motivo de finalización exacto para que el acta registre
    `max_calls`, `token_budget_exceeded` o `timeout`, y no un genérico.
    """

    def __init__(self, reason: Termination, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


@dataclass
class CallUsage:
    """Consumo de una sola llamada al LLM."""

    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    reasoning_tokens: int | None = None  # informativo; ya dentro de output

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        return config.call_cost_usd(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cached_input_tokens=self.cached_input_tokens,
        )

    def validate(self) -> None:
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("los conteos de tokens no pueden ser negativos")
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError(
                f"cached_input_tokens ({self.cached_input_tokens}) excede "
                f"input_tokens ({self.input_tokens}): la caché es un "
                f"subconjunto de la entrada."
            )
        if self.reasoning_tokens is not None:
            if self.reasoning_tokens < 0:
                raise ValueError("reasoning_tokens no puede ser negativo")
            if self.reasoning_tokens > self.output_tokens:
                raise ValueError(
                    f"reasoning_tokens ({self.reasoning_tokens}) excede "
                    f"output_tokens ({self.output_tokens}). Los tokens de "
                    f"razonamiento están DENTRO de los de salida; si el "
                    f"proveedor reporta lo contrario, hay que revisar el "
                    f"mapeo antes de confiar en el costo."
                )


@dataclass
class RunBudget:
    """Los tres techos de una ejecución, compartidos por todos sus roles."""

    max_calls: int = config.MAX_LLM_CALLS
    max_tokens: int = config.MAX_TOKENS
    max_seconds: float = config.MAX_SECONDS
    bus: EventBus | None = None

    calls_used: int = 0
    tokens_used: int = 0
    cost_usd: float = 0.0
    usages: list[CallUsage] = field(default_factory=list)

    _t0: float | None = field(default=None, repr=False)

    # -- ciclo de vida --------------------------------------------
    def start(self) -> RunBudget:
        """Arranca el cronómetro. Idempotente: llamarlo dos veces no
        reinicia el round (importante en el multiagente, donde cada rol
        podría intentar arrancarlo)."""
        if self._t0 is None:
            self._t0 = time.monotonic()
        return self

    @property
    def started(self) -> bool:
        return self._t0 is not None

    @property
    def elapsed(self) -> float:
        if self._t0 is None:
            return 0.0
        return time.monotonic() - self._t0

    # -- control antes de cada llamada ----------------------------
    def check_before_call(self) -> None:
        """Verifica los techos ANTES de gastar en una llamada.

        Lanza BudgetExceeded si ya no queda margen. Se comprueba antes
        porque una llamada que se sabe inviable no debe hacerse: gastaría
        crédito para nada.
        """
        if self._t0 is None:
            self.start()

        if self.calls_used >= self.max_calls:
            self._exceeded(
                Termination.MAX_CALLS,
                f"{self.calls_used}/{self.max_calls} llamadas al LLM",
            )

        if self.elapsed >= self.max_seconds:
            self._exceeded(
                Termination.TIMEOUT,
                f"{self.elapsed:.1f}s de {self.max_seconds:.0f}s",
            )

        if self.tokens_used >= self.max_tokens:
            self._exceeded(
                Termination.TOKEN_BUDGET_EXCEEDED,
                f"{self.tokens_used}/{self.max_tokens} tokens",
            )

    # -- registro después de cada llamada -------------------------
    def record_call(self, usage: CallUsage) -> CallUsage:
        """Registra el consumo de una llamada ya realizada.

        ORDEN IMPORTANTE: la contabilidad se asienta SIEMPRE antes de
        cualquier verificación. Si la llamada se hizo, los tokens se
        gastaron y el dinero se fue: ocultarlo porque excedió el techo
        falsearía el costo reportado.

        Por eso este método puede lanzar BudgetExceeded DESPUÉS de haber
        registrado todo. Cuando lanza, el consumo ya está contabilizado y
        el evento ya se emitió.
        """
        usage.validate()

        self.calls_used += 1
        self.tokens_used += usage.total_tokens
        self.cost_usd += usage.cost_usd
        self.usages.append(usage)

        if self.bus is not None:
            self.bus.emit(
                EventType.LLM_CALL_FINISHED,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cached_input_tokens=usage.cached_input_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                total_tokens=usage.total_tokens,
                cost_usd=round(usage.cost_usd, 8),
            )
            self._emit_budget_update()

        # Techos que solo pueden evaluarse después de conocer el consumo.
        if self.tokens_used > self.max_tokens:
            self._exceeded(
                Termination.TOKEN_BUDGET_EXCEEDED,
                f"{self.tokens_used}/{self.max_tokens} tokens acumulados",
            )
        if self.elapsed > self.max_seconds:
            self._exceeded(
                Termination.TIMEOUT,
                f"{self.elapsed:.1f}s de {self.max_seconds:.0f}s",
            )

        return usage

    # -- medidores para la TUI ------------------------------------
    # Fracciones RESTANTES en [0, 1]. Alimentan las barras animadas.

    @property
    def energy_fraction(self) -> float:
        """Condición 6 — energía restante (tokens)."""
        if self.max_tokens <= 0:
            return 0.0
        return max(0.0, 1.0 - self.tokens_used / self.max_tokens)

    @property
    def punches_fraction(self) -> float:
        """Condición 5 — golpes restantes (llamadas)."""
        if self.max_calls <= 0:
            return 0.0
        return max(0.0, 1.0 - self.calls_used / self.max_calls)

    @property
    def time_fraction(self) -> float:
        """Condición 7 — round restante (segundos)."""
        if self.max_seconds <= 0:
            return 0.0
        return max(0.0, 1.0 - self.elapsed / self.max_seconds)

    @property
    def tokens_remaining(self) -> int:
        return max(0, self.max_tokens - self.tokens_used)

    @property
    def calls_remaining(self) -> int:
        return max(0, self.max_calls - self.calls_used)

    @property
    def seconds_remaining(self) -> float:
        return max(0.0, self.max_seconds - self.elapsed)

    @property
    def exhausted(self) -> bool:
        """¿Se agotó alguno de los tres techos?"""
        return (
            self.calls_used >= self.max_calls
            or self.tokens_used >= self.max_tokens
            or self.elapsed >= self.max_seconds
        )

    def snapshot(self) -> dict[str, float | int]:
        """Estado de los tres medidores, para eventos y para la TUI."""
        return {
            "calls_used": self.calls_used,
            "calls_remaining": self.calls_remaining,
            "tokens_used": self.tokens_used,
            "tokens_remaining": self.tokens_remaining,
            "elapsed": round(self.elapsed, 3),
            "seconds_remaining": round(self.seconds_remaining, 3),
            "cost_usd": round(self.cost_usd, 8),
            "energy_fraction": round(self.energy_fraction, 4),
            "punches_fraction": round(self.punches_fraction, 4),
            "time_fraction": round(self.time_fraction, 4),
        }

    # -- internos -------------------------------------------------
    def _emit_budget_update(self) -> None:
        if self.bus is not None:
            self.bus.emit(EventType.BUDGET_UPDATED, **self.snapshot())

    def _exceeded(self, reason: Termination, detail: str) -> None:
        if self.bus is not None:
            self.bus.emit(
                EventType.BUDGET_EXCEEDED,
                reason=reason.value,
                detail=detail,
                **self.snapshot(),
            )
        raise BudgetExceeded(reason, detail)
