"""
spend_ledger.py — el controlador global de gasto en USD.

Es el segundo candado, independiente de `budget.py`. Aquel limita UNA
ejecución; este limita el EXPERIMENTO COMPLETO y sobrevive a reinicios,
caídas y reanudaciones porque vive en disco.

Por qué hacen falta los dos
---------------------------
Un presupuesto por ejecución correcto no impide gastarse los cinco dólares:
1,200 ejecuciones perfectamente disciplinadas pueden sumar más de lo que
hay en la cuenta. El ledger es lo que garantiza que el experimento se
detenga ANTES del tope, no después de descubrir el saldo en cero.

Crédito total USD 5. Tope duro del experimento USD 4.

Separación entre simulado y real
--------------------------------
Regla de honestidad del proyecto: un modo simulado debe marcarse como
SIMULACIÓN y mantener sus datos separados de los reales. El ledger cumple
esa regla contabilizando el gasto simulado en un contador aparte que NO
consume tope. Si se mezclaran, el gasto reportado del experimento sería
falso en una dirección o en la otra.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from events import EventBus, EventType


class SpendCapReached(RuntimeError):
    """El gasto acumulado alcanzó el tope duro. El experimento se detiene."""

    def __init__(self, spent: float, cap: float, detail: str = "") -> None:
        msg = (
            f"Tope de gasto alcanzado: ${spent:.4f} de ${cap:.2f}. "
            f"El experimento se detiene."
        )
        if detail:
            msg += f" {detail}"
        super().__init__(msg)
        self.spent = spent
        self.cap = cap


@dataclass
class LedgerState:
    """Lo que se persiste en disco."""

    # --- gasto REAL, el único que consume tope -------------------
    total_usd: float = 0.0
    n_calls: int = 0
    n_runs: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0

    # --- gasto SIMULADO, contabilizado aparte --------------------
    # No consume tope. Existe para poder decir cuánto HABRÍA costado una
    # corrida simulada, sin contaminar la cifra real.
    simulated_usd: float = 0.0
    simulated_calls: int = 0
    simulated_runs: int = 0

    # --- trazabilidad --------------------------------------------
    cap_usd: float = config.SPEND_CAP_USD
    model: str = config.MODEL
    pricing_consulted_on: str = config.PRICING_CONSULTED_ON
    created_at: str = ""
    updated_at: str = ""
    by_mode: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LedgerState:
        conocidos = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in conocidos})


class SpendLedger:
    """Contador de gasto acumulado, persistente y con tope duro.

    Seguro para uso concurrente dentro del proceso (lock) y resistente a
    corte de energía (escritura atómica con `os.replace`).

    Uso típico desde el runner:

        ledger = SpendLedger()
        ledger.require_headroom(estimate_usd=0.01)   # antes de la ejecución
        ...                                          # se ejecuta el combate
        ledger.record(budget.cost_usd, mode=Mode.BENCHMARK, ...)
    """

    def __init__(
        self,
        path: Path | None = None,
        cap_usd: float | None = None,
        bus: EventBus | None = None,
    ) -> None:
        self.path = path or config.LEDGER_PATH
        self.cap_usd = config.SPEND_CAP_USD if cap_usd is None else cap_usd
        self.bus = bus
        self._lock = threading.Lock()
        self._state = self._load()

    # -- persistencia ---------------------------------------------
    def _load(self) -> LedgerState:
        if not self.path.exists():
            ahora = datetime.now(timezone.utc).isoformat(timespec="seconds")
            return LedgerState(
                cap_usd=self.cap_usd, created_at=ahora, updated_at=ahora
            )
        try:
            datos = json.loads(self.path.read_text(encoding="utf-8"))
            estado = LedgerState.from_dict(datos)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            # Un ledger corrupto no se "arregla" poniéndolo en cero: eso
            # borraría el registro de dinero ya gastado y permitiría
            # volver a gastarlo. Se falla y se decide a mano.
            raise RuntimeError(
                f"El ledger en {self.path} está corrupto y no se puede leer "
                f"({exc}). NO se reinicia automáticamente: hacerlo olvidaría "
                f"gasto ya realizado. Revisa el archivo a mano, o muévelo "
                f"aparte si de verdad quieres empezar de cero."
            ) from exc

        # El tope vigente manda sobre el guardado, pero se avisa.
        if abs(estado.cap_usd - self.cap_usd) > 1e-9:
            estado.cap_usd = self.cap_usd
        return estado

    def _save(self) -> None:
        """Escritura atómica: temp + replace. Si el proceso muere a mitad,
        el archivo anterior queda intacto."""
        self._state.updated_at = datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)

        fd, tmp = tempfile.mkstemp(
            dir=str(self.path.parent), prefix=".ledger-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self._state.to_dict(), fh, ensure_ascii=False, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)  # atómico, también en Windows
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    # -- lectura --------------------------------------------------
    @property
    def spent(self) -> float:
        """Gasto REAL acumulado en USD. El simulado no entra aquí."""
        with self._lock:
            return self._state.total_usd

    @property
    def remaining(self) -> float:
        with self._lock:
            return max(0.0, self._state.cap_usd - self._state.total_usd)

    @property
    def fraction_used(self) -> float:
        with self._lock:
            if self._state.cap_usd <= 0:
                return 1.0
            return min(1.0, self._state.total_usd / self._state.cap_usd)

    @property
    def state(self) -> LedgerState:
        with self._lock:
            return LedgerState.from_dict(self._state.to_dict())

    # -- control antes de gastar ----------------------------------
    def can_afford(self, estimate_usd: float) -> bool:
        return self.remaining >= estimate_usd

    def require_headroom(self, estimate_usd: float = 0.0) -> None:
        """Verifica que quede margen ANTES de lanzar una ejecución.

        Lanza SpendCapReached si no. El runner lo captura, marca la
        ejecución con `spend_cap_reached` y detiene el experimento de forma
        ordenada, conservando todo lo ya guardado.
        """
        restante = self.remaining
        if restante <= 0:
            self._emit_cap_reached("sin margen restante")
            raise SpendCapReached(self.spent, self.cap_usd)
        if estimate_usd > restante:
            self._emit_cap_reached(
                f"la siguiente ejecución se estima en ${estimate_usd:.4f} "
                f"y solo quedan ${restante:.4f}"
            )
            raise SpendCapReached(
                self.spent,
                self.cap_usd,
                f"La siguiente ejecución (~${estimate_usd:.4f}) no cabe en "
                f"los ${restante:.4f} restantes.",
            )

    # -- registro de gasto ----------------------------------------
    def record(
        self,
        cost_usd: float,
        *,
        mode: str = "",
        n_calls: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_input_tokens: int = 0,
        simulated: bool = False,
    ) -> float:
        """Asienta el gasto de una ejecución y devuelve el acumulado real.

        `simulated=True` contabiliza en los contadores de SIMULACIÓN, que
        no consumen tope y se reportan aparte. Nunca se mezclan con el
        gasto real.

        El asiento se persiste SIEMPRE, incluso si con él se cruza el tope:
        el dinero ya se gastó y el registro debe reflejarlo. El corte lo
        aplica `require_headroom` en la ejecución siguiente.
        """
        if cost_usd < 0:
            raise ValueError(f"cost_usd no puede ser negativo, es {cost_usd}")

        with self._lock:
            if simulated:
                self._state.simulated_usd += cost_usd
                self._state.simulated_calls += n_calls
                self._state.simulated_runs += 1
            else:
                self._state.total_usd += cost_usd
                self._state.n_calls += n_calls
                self._state.n_runs += 1
                self._state.input_tokens += input_tokens
                self._state.output_tokens += output_tokens
                self._state.cached_input_tokens += cached_input_tokens
                if mode:
                    self._state.by_mode[mode] = (
                        self._state.by_mode.get(mode, 0.0) + cost_usd
                    )
            self._save()
            total = self._state.total_usd
            cap = self._state.cap_usd

        if self.bus is not None and not simulated:
            self.bus.emit(
                EventType.SPEND_RECORDED,
                cost_usd=round(cost_usd, 8),
                total_usd=round(total, 8),
                cap_usd=cap,
                remaining_usd=round(max(0.0, cap - total), 8),
                fraction_used=round(min(1.0, total / cap) if cap > 0 else 1.0, 4),
                simulated=False,
            )

        return total

    # -- avisos ---------------------------------------------------
    @property
    def should_warn(self) -> bool:
        """¿Cruzamos el umbral de aviso? Advierte, no detiene."""
        return self.fraction_used >= config.SPEND_WARN_FRACTION

    def _emit_cap_reached(self, detail: str) -> None:
        if self.bus is not None:
            self.bus.emit(
                EventType.SPEND_CAP_REACHED,
                total_usd=round(self.spent, 8),
                cap_usd=self.cap_usd,
                detail=detail,
            )

    # -- reporte --------------------------------------------------
    def summary(self) -> str:
        s = self.state
        lineas = [
            f"Gasto real       ${s.total_usd:.4f} de ${s.cap_usd:.2f} "
            f"({self.fraction_used * 100:.1f}%)",
            f"Restante         ${self.remaining:.4f}",
            f"Ejecuciones      {s.n_runs:,}  ·  llamadas {s.n_calls:,}",
            f"Tokens           entrada {s.input_tokens:,} "
            f"(caché {s.cached_input_tokens:,})  ·  salida {s.output_tokens:,}",
            f"Modelo           {s.model}  ·  precios de {s.pricing_consulted_on}",
        ]
        if s.simulated_runs:
            lineas.append(
                f"SIMULACIÓN       ${s.simulated_usd:.4f} en {s.simulated_runs:,} "
                f"ejecuciones — NO consume tope, no es gasto real"
            )
        if s.by_mode:
            desglose = "  ·  ".join(
                f"{m}: ${v:.4f}" for m, v in sorted(s.by_mode.items())
            )
            lineas.append(f"Por modo         {desglose}")
        return "\n".join(lineas)


if __name__ == "__main__":
    ledger = SpendLedger()
    print(ledger.summary())
