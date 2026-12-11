"""
El controlador global de gasto.

Es el candado que impide que 1,200 ejecuciones individualmente
disciplinadas se coman los cinco dólares. Lo que se verifica aquí:

  * Sobrevive a reinicios (vive en disco).
  * Detiene el experimento ANTES de cruzar el tope, no después.
  * El gasto simulado NO se mezcla con el real.
  * Un ledger corrupto no se reinicia en silencio.

Todos los tests usan `tmp_path`: ninguno toca el ledger real del proyecto.
"""

from __future__ import annotations

import json

import pytest

import config
from events import EventBus, EventType
from spend_ledger import SpendCapReached, SpendLedger


@pytest.fixture
def ledger(tmp_path):
    """Ledger aislado con tope de USD 1.00 para que las cuentas sean fáciles."""
    return SpendLedger(path=tmp_path / "ledger.json", cap_usd=1.00)


# ===================================================================
# Contabilidad básica
# ===================================================================


def test_un_ledger_nuevo_arranca_en_cero(ledger):
    assert ledger.spent == 0.0
    assert ledger.remaining == 1.00
    assert ledger.fraction_used == 0.0


def test_el_gasto_se_acumula(ledger):
    ledger.record(0.10, mode="pilot", n_calls=3)
    ledger.record(0.25, mode="benchmark", n_calls=7)

    assert ledger.spent == pytest.approx(0.35)
    assert ledger.remaining == pytest.approx(0.65)
    assert ledger.state.n_calls == 10
    assert ledger.state.n_runs == 2


def test_el_desglose_por_modo_se_mantiene(ledger):
    ledger.record(0.10, mode="pilot")
    ledger.record(0.30, mode="benchmark")
    ledger.record(0.05, mode="pilot")

    por_modo = ledger.state.by_mode
    assert por_modo["pilot"] == pytest.approx(0.15)
    assert por_modo["benchmark"] == pytest.approx(0.30)


def test_se_rechaza_un_gasto_negativo(ledger):
    with pytest.raises(ValueError, match="negativo"):
        ledger.record(-0.5)


def test_los_tokens_se_acumulan_para_el_acta(ledger):
    ledger.record(0.01, input_tokens=1_000, output_tokens=200, cached_input_tokens=300)
    ledger.record(0.01, input_tokens=2_000, output_tokens=400, cached_input_tokens=100)

    s = ledger.state
    assert s.input_tokens == 3_000
    assert s.output_tokens == 600
    assert s.cached_input_tokens == 400


# ===================================================================
# Persistencia: sobrevive a reinicios
# ===================================================================


def test_el_gasto_sobrevive_a_reiniciar_el_proceso(tmp_path):
    """El punto entero del ledger: si el proceso muere a la ejecución 700,
    al reanudar no se debe volver a gastar lo ya gastado."""
    ruta = tmp_path / "ledger.json"

    primero = SpendLedger(path=ruta, cap_usd=4.00)
    primero.record(1.23, mode="benchmark", n_calls=500)

    # Nuevo proceso, mismo archivo.
    segundo = SpendLedger(path=ruta, cap_usd=4.00)
    assert segundo.spent == pytest.approx(1.23)
    assert segundo.state.n_calls == 500
    assert segundo.remaining == pytest.approx(2.77)


def test_el_archivo_es_json_legible(tmp_path):
    ruta = tmp_path / "ledger.json"
    led = SpendLedger(path=ruta, cap_usd=4.00)
    led.record(0.5, mode="pilot", n_calls=2)

    datos = json.loads(ruta.read_text(encoding="utf-8"))
    assert datos["total_usd"] == pytest.approx(0.5)
    assert datos["cap_usd"] == 4.00
    assert datos["model"] == config.MODEL
    assert datos["pricing_consulted_on"] == config.PRICING_CONSULTED_ON


def test_la_escritura_no_deja_archivos_temporales(tmp_path):
    ruta = tmp_path / "ledger.json"
    led = SpendLedger(path=ruta, cap_usd=4.00)
    for _ in range(5):
        led.record(0.01)

    sobrantes = list(tmp_path.glob(".ledger-*.tmp"))
    assert sobrantes == [], f"quedaron temporales sin limpiar: {sobrantes}"


def test_un_ledger_corrupto_no_se_reinicia_en_silencio(tmp_path):
    """Ponerlo en cero borraría el registro de dinero ya gastado y
    permitiría volver a gastarlo. Se falla y se decide a mano."""
    ruta = tmp_path / "ledger.json"
    ruta.write_text("{ esto no es json valido", encoding="utf-8")

    with pytest.raises(RuntimeError) as exc:
        SpendLedger(path=ruta)

    mensaje = str(exc.value)
    assert "corrupto" in mensaje
    assert "NO se reinicia" in mensaje


# ===================================================================
# El tope duro
# ===================================================================


def test_require_headroom_pasa_si_hay_margen(ledger):
    ledger.record(0.50)
    ledger.require_headroom(estimate_usd=0.10)  # no debe lanzar


def test_require_headroom_detiene_antes_de_cruzar_el_tope(ledger):
    """ANTES, no después: la ejecución que no cabe no se lanza."""
    ledger.record(0.95)

    with pytest.raises(SpendCapReached) as exc:
        ledger.require_headroom(estimate_usd=0.20)

    assert "no cabe" in str(exc.value)
    # Y el gasto no cambió: la ejecución no ocurrió.
    assert ledger.spent == pytest.approx(0.95)


def test_require_headroom_detiene_cuando_no_queda_nada(ledger):
    ledger.record(1.00)
    assert ledger.remaining == 0.0

    with pytest.raises(SpendCapReached):
        ledger.require_headroom()


def test_can_afford_responde_sin_lanzar(ledger):
    ledger.record(0.90)
    assert ledger.can_afford(0.05) is True
    assert ledger.can_afford(0.50) is False


def test_el_gasto_se_registra_aunque_cruce_el_tope(ledger):
    """Si la llamada se hizo, el dinero se fue. El registro debe
    reflejarlo; el corte lo aplica la ejecución siguiente."""
    ledger.record(0.99)
    ledger.record(0.50)  # cruza el tope de 1.00

    assert ledger.spent == pytest.approx(1.49)
    assert ledger.remaining == 0.0

    # Y la próxima ejecución ya no se lanza.
    with pytest.raises(SpendCapReached):
        ledger.require_headroom(0.01)


def test_la_fraccion_usada_se_satura_en_uno(ledger):
    """La barra de gasto de la TUI no debe pasar del 100%."""
    ledger.record(3.00)
    assert ledger.fraction_used == 1.0


def test_el_aviso_se_dispara_al_80_por_ciento(ledger):
    assert config.SPEND_WARN_FRACTION == 0.80

    ledger.record(0.70)
    assert ledger.should_warn is False

    ledger.record(0.15)  # total 0.85
    assert ledger.should_warn is True


# ===================================================================
# SIMULACIÓN separada del gasto real
# ===================================================================


def test_el_gasto_simulado_no_consume_tope(ledger):
    """Regla de honestidad: el modo simulado se marca como SIMULACIÓN y sus
    datos se mantienen separados de los reales."""
    ledger.record(5.00, simulated=True, n_calls=1_000)

    assert ledger.spent == 0.0           # el gasto REAL sigue en cero
    assert ledger.remaining == 1.00      # el tope está intacto
    assert ledger.state.simulated_usd == pytest.approx(5.00)
    assert ledger.state.simulated_runs == 1
    assert ledger.state.simulated_calls == 1_000

    # Y no bloquea una ejecución real.
    ledger.require_headroom(0.10)


def test_lo_simulado_y_lo_real_no_se_mezclan(ledger):
    ledger.record(0.20, simulated=False, n_calls=5)
    ledger.record(0.80, simulated=True, n_calls=50)

    s = ledger.state
    assert s.total_usd == pytest.approx(0.20)
    assert s.n_calls == 5
    assert s.simulated_usd == pytest.approx(0.80)
    assert s.simulated_calls == 50


def test_el_resumen_marca_la_simulacion_como_no_real(ledger):
    ledger.record(0.30, simulated=True)
    resumen = ledger.summary()

    assert "SIMULACIÓN" in resumen
    assert "no es gasto real" in resumen


def test_el_resumen_no_menciona_simulacion_si_no_hubo(ledger):
    ledger.record(0.30)
    assert "SIMULACIÓN" not in ledger.summary()


# ===================================================================
# Eventos
# ===================================================================


def test_el_gasto_real_emite_evento(tmp_path):
    bus = EventBus()
    led = SpendLedger(path=tmp_path / "l.json", cap_usd=1.00, bus=bus)
    led.record(0.25, mode="live", n_calls=2)

    eventos = bus.events_of(EventType.SPEND_RECORDED)
    assert len(eventos) == 1

    p = eventos[0].payload
    assert p["cost_usd"] == pytest.approx(0.25)
    assert p["total_usd"] == pytest.approx(0.25)
    assert p["remaining_usd"] == pytest.approx(0.75)
    assert p["simulated"] is False


def test_el_gasto_simulado_no_emite_evento_de_gasto_real(tmp_path):
    """La TUI no debe mover la barra de gasto real por una simulación."""
    bus = EventBus()
    led = SpendLedger(path=tmp_path / "l.json", cap_usd=1.00, bus=bus)
    led.record(0.25, simulated=True)

    assert bus.events_of(EventType.SPEND_RECORDED) == ()


def test_alcanzar_el_tope_emite_evento(tmp_path):
    bus = EventBus()
    led = SpendLedger(path=tmp_path / "l.json", cap_usd=1.00, bus=bus)
    led.record(1.00)

    with pytest.raises(SpendCapReached):
        led.require_headroom(0.01)

    eventos = bus.events_of(EventType.SPEND_CAP_REACHED)
    assert len(eventos) == 1
    assert eventos[0].payload["cap_usd"] == 1.00


# ===================================================================
# Integración con el presupuesto por ejecución
# ===================================================================


def test_el_costo_de_una_ejecucion_llega_al_ledger(tmp_path):
    """Los dos candados encajan: `RunBudget` acumula el costo de la
    ejecución y el ledger lo asienta en el total del experimento."""
    from budget import CallUsage, RunBudget

    led = SpendLedger(path=tmp_path / "l.json", cap_usd=4.00)
    presupuesto = RunBudget(max_tokens=100_000).start()

    presupuesto.record_call(CallUsage(input_tokens=2_000, output_tokens=500))
    presupuesto.record_call(CallUsage(input_tokens=3_000, output_tokens=700))

    led.record(
        presupuesto.cost_usd,
        mode="pilot",
        n_calls=presupuesto.calls_used,
        input_tokens=sum(u.input_tokens for u in presupuesto.usages),
        output_tokens=sum(u.output_tokens for u in presupuesto.usages),
    )

    assert led.spent == pytest.approx(presupuesto.cost_usd)
    assert led.state.n_calls == 2
    assert led.state.input_tokens == 5_000
    assert led.state.output_tokens == 1_200


def test_el_tope_real_del_proyecto_es_cuatro_dolares():
    """Valor por defecto, sin tocar el ledger del proyecto."""
    assert config.SPEND_CAP_USD == 4.00
    assert config.TOTAL_CREDIT_USD == 5.00
