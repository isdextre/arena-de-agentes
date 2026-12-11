"""
El presupuesto por ejecución: condiciones 5, 6 y 7 del combate.

El test más importante de este archivo es
`test_los_tres_roles_del_multiagente_comparten_un_solo_presupuesto`.
Es la condición que hace honesta toda la comparación: si el multiagente
recibiera tres presupuestos, ganaría por tener más recursos y no por estar
mejor organizado, y la ponencia entera perdería sentido.
"""

from __future__ import annotations

import pytest

import config
from budget import BudgetExceeded, CallUsage, RunBudget
from config import Termination
from events import EventBus, EventType


def usage(input_tokens: int = 100, output_tokens: int = 50, **kw) -> CallUsage:
    return CallUsage(input_tokens=input_tokens, output_tokens=output_tokens, **kw)


# ===================================================================
# Los techos son GLOBALES, no cuotas por rol
# ===================================================================


def test_los_tres_roles_del_multiagente_comparten_un_solo_presupuesto():
    """Condición central del combate.

    Se simula el reparto real: el planificador consume la mayor parte y a
    los otros dos roles les queda el resto. Nadie recibe un presupuesto
    nuevo al cambiar de rol.
    """
    presupuesto = RunBudget(max_tokens=8_000, max_calls=15).start()

    # El planificador se lleva 6,000 de los 8,000 tokens.
    presupuesto.record_call(usage(input_tokens=5_000, output_tokens=1_000))
    assert presupuesto.tokens_remaining == 2_000

    # Al ejecutor le quedan 2,000, no 8,000.
    presupuesto.record_call(usage(input_tokens=1_200, output_tokens=300))
    assert presupuesto.tokens_remaining == 500

    # Y el verificador se queda sin energía: el techo es uno para los tres.
    with pytest.raises(BudgetExceeded) as exc:
        presupuesto.record_call(usage(input_tokens=600, output_tokens=200))

    assert exc.value.reason is Termination.TOKEN_BUDGET_EXCEEDED
    assert presupuesto.calls_used == 3  # las tres llamadas se contabilizaron


def test_las_llamadas_tambien_son_un_techo_compartido():
    presupuesto = RunBudget(max_calls=3, max_tokens=1_000_000).start()
    for _ in range(3):
        presupuesto.record_call(usage(1, 1))

    with pytest.raises(BudgetExceeded) as exc:
        presupuesto.check_before_call()
    assert exc.value.reason is Termination.MAX_CALLS


def test_el_cronometro_no_se_reinicia_al_cambiar_de_rol():
    """Si cada rol pudiera arrancar el round de nuevo, el multiagente
    tendría 360 segundos en vez de 120."""
    presupuesto = RunBudget().start()
    t_inicial = presupuesto.elapsed

    presupuesto.start()  # el "planificador" intenta arrancar
    presupuesto.start()  # el "ejecutor" también
    presupuesto.start()  # y el "verificador"

    assert presupuesto.elapsed >= t_inicial
    # Sigue siendo el mismo cronómetro: nunca volvió a cero.
    assert presupuesto.started


# ===================================================================
# Control antes de la llamada
# ===================================================================


def test_no_se_hace_una_llamada_que_se_sabe_inviable():
    """Gastar crédito en una llamada condenada es tirar dinero."""
    presupuesto = RunBudget(max_calls=1).start()
    presupuesto.record_call(usage())

    with pytest.raises(BudgetExceeded):
        presupuesto.check_before_call()


def test_check_before_call_detecta_el_fin_del_round():
    presupuesto = RunBudget(max_seconds=0.0).start()
    with pytest.raises(BudgetExceeded) as exc:
        presupuesto.check_before_call()
    assert exc.value.reason is Termination.TIMEOUT


def test_check_before_call_detecta_la_energia_agotada():
    presupuesto = RunBudget(max_tokens=100, max_calls=99).start()
    presupuesto.record_call(usage(input_tokens=60, output_tokens=40))  # exactamente 100

    with pytest.raises(BudgetExceeded) as exc:
        presupuesto.check_before_call()
    assert exc.value.reason is Termination.TOKEN_BUDGET_EXCEEDED


def test_check_before_call_arranca_el_cronometro_si_hacia_falta():
    presupuesto = RunBudget()
    assert not presupuesto.started
    presupuesto.check_before_call()
    assert presupuesto.started


# ===================================================================
# La contabilidad se asienta ANTES de cualquier corte
# ===================================================================


def test_el_consumo_se_contabiliza_aunque_exceda_el_techo():
    """Regla de honestidad: si la llamada se hizo, los tokens se gastaron y
    el dinero se fue. Ocultarlo porque excedió el techo falsearía el costo
    reportado del experimento."""
    presupuesto = RunBudget(max_tokens=100).start()

    with pytest.raises(BudgetExceeded):
        presupuesto.record_call(usage(input_tokens=500, output_tokens=500))

    # El consumo real quedó registrado, no se perdió.
    assert presupuesto.tokens_used == 1_000
    assert presupuesto.calls_used == 1
    assert presupuesto.cost_usd > 0
    assert len(presupuesto.usages) == 1


def test_el_evento_se_emite_aunque_la_llamada_exceda_el_techo():
    """La TUI debe mostrar el golpe que agotó la energía, no perderlo."""
    bus = EventBus()
    presupuesto = RunBudget(max_tokens=100, bus=bus).start()

    with pytest.raises(BudgetExceeded):
        presupuesto.record_call(usage(input_tokens=500, output_tokens=500))

    tipos = [e.type for e in bus.events]
    assert EventType.LLM_CALL_FINISHED in tipos
    assert EventType.BUDGET_EXCEEDED in tipos
    # Y en ese orden: primero el golpe, después el corte.
    assert tipos.index(EventType.LLM_CALL_FINISHED) < tipos.index(
        EventType.BUDGET_EXCEEDED
    )


# ===================================================================
# Conteo de tokens y costo
# ===================================================================


def test_el_total_suma_entrada_y_salida():
    u = usage(input_tokens=1_200, output_tokens=300)
    assert u.total_tokens == 1_500


def test_los_tokens_de_razonamiento_no_se_suman_al_total():
    """Ya están DENTRO de los de salida. Sumarlos duplicaría el consumo."""
    u = CallUsage(input_tokens=1_000, output_tokens=500, reasoning_tokens=400)
    assert u.total_tokens == 1_500  # no 1,900
    # Y tampoco inflan el costo.
    sin_razonamiento = CallUsage(input_tokens=1_000, output_tokens=500)
    assert u.cost_usd == pytest.approx(sin_razonamiento.cost_usd)


def test_se_rechaza_un_razonamiento_mayor_que_la_salida():
    """Si el proveedor reporta eso, el mapeo está mal y hay que revisarlo
    antes de confiar en el costo."""
    u = CallUsage(input_tokens=100, output_tokens=50, reasoning_tokens=80)
    with pytest.raises(ValueError, match="DENTRO"):
        u.validate()


def test_se_rechaza_una_cache_mayor_que_la_entrada():
    u = CallUsage(input_tokens=100, output_tokens=50, cached_input_tokens=200)
    with pytest.raises(ValueError, match="subconjunto"):
        u.validate()


def test_se_rechazan_conteos_negativos():
    with pytest.raises(ValueError, match="negativos"):
        CallUsage(input_tokens=-1, output_tokens=0).validate()


def test_el_costo_acumulado_es_la_suma_de_las_llamadas():
    presupuesto = RunBudget(max_tokens=1_000_000).start()
    u1 = presupuesto.record_call(usage(input_tokens=1_000, output_tokens=200))
    u2 = presupuesto.record_call(usage(input_tokens=2_000, output_tokens=400))
    assert presupuesto.cost_usd == pytest.approx(u1.cost_usd + u2.cost_usd)


def test_la_cache_reduce_el_costo_sin_cambiar_el_conteo_de_tokens():
    caro = CallUsage(input_tokens=10_000, output_tokens=100)
    barato = CallUsage(input_tokens=10_000, output_tokens=100, cached_input_tokens=9_000)

    assert caro.total_tokens == barato.total_tokens  # el techo no distingue
    assert barato.cost_usd < caro.cost_usd           # el bolsillo sí


# ===================================================================
# Los medidores de la TUI
# ===================================================================


def test_los_medidores_arrancan_llenos():
    presupuesto = RunBudget().start()
    assert presupuesto.energy_fraction == pytest.approx(1.0)
    assert presupuesto.punches_fraction == pytest.approx(1.0)
    assert presupuesto.time_fraction == pytest.approx(1.0, abs=0.01)


def test_la_barra_de_energia_corresponde_a_los_8000_tokens():
    presupuesto = RunBudget(max_tokens=8_000).start()
    presupuesto.record_call(usage(input_tokens=1_600, output_tokens=400))  # 2,000
    assert presupuesto.energy_fraction == pytest.approx(0.75)
    assert presupuesto.tokens_remaining == 6_000


def test_el_contador_de_golpes_corresponde_a_las_15_llamadas():
    presupuesto = RunBudget(max_calls=15, max_tokens=1_000_000).start()
    for _ in range(5):
        presupuesto.record_call(usage(1, 1))
    assert presupuesto.punches_fraction == pytest.approx(1 - 5 / 15)
    assert presupuesto.calls_remaining == 10


def test_los_medidores_nunca_bajan_de_cero():
    """Una barra negativa rompería el render de la TUI."""
    presupuesto = RunBudget(max_tokens=100, max_calls=1).start()
    with pytest.raises(BudgetExceeded):
        presupuesto.record_call(usage(input_tokens=5_000, output_tokens=5_000))

    assert presupuesto.energy_fraction == 0.0
    assert presupuesto.tokens_remaining == 0
    assert presupuesto.seconds_remaining >= 0.0


def test_el_snapshot_trae_los_tres_medidores():
    presupuesto = RunBudget().start()
    presupuesto.record_call(usage(input_tokens=800, output_tokens=200))
    s = presupuesto.snapshot()

    for clave in (
        "calls_used",
        "calls_remaining",
        "tokens_used",
        "tokens_remaining",
        "elapsed",
        "seconds_remaining",
        "cost_usd",
        "energy_fraction",
        "punches_fraction",
        "time_fraction",
    ):
        assert clave in s, f"el snapshot no trae '{clave}'"

    assert s["tokens_used"] == 1_000
    assert s["calls_used"] == 1


def test_exhausted_detecta_cada_uno_de_los_tres_techos():
    sin_golpes = RunBudget(max_calls=1, max_tokens=10**9).start()
    sin_golpes.record_call(usage(1, 1))
    assert sin_golpes.exhausted

    sin_energia = RunBudget(max_calls=99, max_tokens=10).start()
    with pytest.raises(BudgetExceeded):
        sin_energia.record_call(usage(input_tokens=10, output_tokens=10))
    assert sin_energia.exhausted

    sin_round = RunBudget(max_seconds=0.0).start()
    assert sin_round.exhausted


# ===================================================================
# Eventos para la TUI
# ===================================================================


def test_cada_llamada_emite_golpe_y_actualizacion_de_medidores():
    bus = EventBus()
    presupuesto = RunBudget(bus=bus).start()
    presupuesto.record_call(usage(input_tokens=800, output_tokens=200))

    tipos = [e.type for e in bus.events]
    assert tipos == [EventType.LLM_CALL_FINISHED, EventType.BUDGET_UPDATED]


def test_el_evento_de_golpe_trae_lo_que_la_tui_necesita():
    bus = EventBus()
    presupuesto = RunBudget(bus=bus).start()
    presupuesto.record_call(
        CallUsage(
            input_tokens=1_000,
            output_tokens=300,
            cached_input_tokens=200,
            reasoning_tokens=150,
        )
    )

    golpe = bus.events_of(EventType.LLM_CALL_FINISHED)[0].payload
    assert golpe["input_tokens"] == 1_000
    assert golpe["output_tokens"] == 300
    assert golpe["cached_input_tokens"] == 200
    assert golpe["reasoning_tokens"] == 150  # conteo, no texto
    assert golpe["total_tokens"] == 1_300
    assert golpe["cost_usd"] > 0


def test_el_presupuesto_funciona_sin_bus():
    """El motor debe poder correr sin interfaz: el benchmark de 1,200
    ejecuciones no necesita una TUI escuchando."""
    presupuesto = RunBudget(bus=None).start()
    presupuesto.record_call(usage())
    assert presupuesto.calls_used == 1


# ===================================================================
# Valores por defecto: los del combate
# ===================================================================


def test_los_valores_por_defecto_son_las_condiciones_del_combate():
    presupuesto = RunBudget()
    assert presupuesto.max_calls == config.MAX_LLM_CALLS == 15
    assert presupuesto.max_tokens == config.MAX_TOKENS == 8_000
    assert presupuesto.max_seconds == config.MAX_SECONDS == 120.0


def test_el_motivo_de_corte_viaja_en_la_excepcion():
    """El acta debe registrar `max_calls` o `token_budget_exceeded`, no un
    genérico."""
    presupuesto = RunBudget(max_calls=0).start()
    with pytest.raises(BudgetExceeded) as exc:
        presupuesto.check_before_call()

    assert exc.value.reason is Termination.MAX_CALLS
    assert exc.value.reason.value in {t.value for t in Termination}
    assert exc.value.detail
