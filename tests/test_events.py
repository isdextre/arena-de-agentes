"""
El flujo de eventos: el contrato entre el motor y la TUI.

Lo que se verifica aquí sostiene dos promesas del proyecto:

  1. "Todos los indicadores deben alimentarse de eventos reales."
     El reductor `CombatState` debe reconstruir exactamente el mismo
     estado desde el bus en vivo y desde el JSONL guardado. Si divergen,
     habría dos verdades posibles sobre lo que pasó.

  2. "No mostrar cadenas privadas de razonamiento del modelo."
     El bus debe RECHAZAR esos payloads, no filtrarlos en silencio.
"""

from __future__ import annotations

import json

import pytest

from events import (
    CombatState,
    Event,
    EventBus,
    EventType,
    ReasoningLeakError,
    read_events,
    replay,
    write_events,
)


# ===================================================================
# La regla de honestidad, hecha estructural
# ===================================================================


@pytest.mark.parametrize(
    "clave",
    [
        "reasoning",
        "reasoning_content",
        "thinking",
        "chain_of_thought",
        "cot",
        "internal_monologue",
        "scratchpad",
        "thoughts",
    ],
)
def test_el_bus_rechaza_razonamiento_privado(clave):
    bus = EventBus()
    with pytest.raises(ReasoningLeakError, match="razonamiento"):
        bus.emit(EventType.NOTICE, **{clave: "el modelo pensó esto en privado"})


def test_el_rechazo_alcanza_cualquier_nivel_de_anidamiento():
    """Una fuga escondida en un dict anidado debe detectarse igual."""
    bus = EventBus()
    with pytest.raises(ReasoningLeakError):
        bus.emit(
            EventType.LLM_CALL_FINISHED,
            response={"output": [{"thinking": "cadena privada"}]},
        )


def test_el_rechazo_alcanza_dentro_de_listas():
    bus = EventBus()
    with pytest.raises(ReasoningLeakError):
        bus.emit(EventType.NOTICE, items=[{"ok": 1}, {"chain_of_thought": "x"}])


def test_no_se_filtra_en_silencio_sino_que_lanza():
    """Un filtrado silencioso dejaría la regla sin enforcement: el agente
    seguiría enviando razonamiento y nadie se enteraría."""
    bus = EventBus()
    with pytest.raises(ReasoningLeakError):
        bus.emit(EventType.NOTICE, reasoning="x")
    # Y el evento NO debe haberse registrado.
    assert bus.events == ()


def test_reasoning_tokens_si_esta_permitido_porque_es_un_conteo():
    """Hace falta para el presupuesto. Es un número, no el texto."""
    bus = EventBus()
    bus.emit(EventType.LLM_CALL_FINISHED, reasoning_tokens=128, total_tokens=500)
    assert bus.events[0].payload["reasoning_tokens"] == 128


def test_reasoning_tokens_rechaza_texto():
    """Si alguien intenta colar la cadena usando el nombre permitido, se
    detecta: ese campo solo admite un conteo."""
    bus = EventBus()
    with pytest.raises(ReasoningLeakError, match="CONTEO"):
        bus.emit(EventType.LLM_CALL_FINISHED, reasoning_tokens="pensé mucho")


def test_los_artefactos_observables_si_estan_permitidos():
    """Planes explícitos, llamadas a herramientas y respuestas son
    observables: la regla los permite expresamente."""
    bus = EventBus()
    bus.emit(EventType.PLAN_CREATED, plan=["leer doc", "calcular", "responder"])
    bus.emit(EventType.TOOL_CALL_FINISHED, tool_name="calculator", tool_result="42")
    bus.emit(EventType.ANSWER_SUBMITTED, answer="1490.00")
    assert len(bus.events) == 3


# ===================================================================
# Mecánica del bus
# ===================================================================


def test_la_secuencia_es_monotona_desde_cero():
    bus = EventBus()
    for _ in range(5):
        bus.emit(EventType.NOTICE, msg="x")
    assert [e.seq for e in bus.events] == [0, 1, 2, 3, 4]


def test_el_tiempo_relativo_no_decrece():
    bus = EventBus()
    for _ in range(5):
        bus.emit(EventType.NOTICE, msg="x")
    tiempos = [e.t for e in bus.events]
    assert tiempos == sorted(tiempos)
    assert tiempos[0] >= 0.0


def test_todos_los_eventos_comparten_el_run_id():
    bus = EventBus(run_id="combate-007")
    bus.emit(EventType.RUN_STARTED, architecture="react", task_id="MATH-E1")
    bus.emit(EventType.RUN_FINISHED)
    assert all(e.run_id == "combate-007" for e in bus.events)


def test_los_suscriptores_reciben_cada_evento():
    bus = EventBus()
    recibidos: list[Event] = []
    bus.subscribe(recibidos.append)

    bus.emit(EventType.NOTICE, msg="a")
    bus.emit(EventType.NOTICE, msg="b")

    assert [e.payload["msg"] for e in recibidos] == ["a", "b"]


def test_darse_de_baja_detiene_la_entrega():
    bus = EventBus()
    recibidos: list[Event] = []
    baja = bus.subscribe(recibidos.append)

    bus.emit(EventType.NOTICE, msg="antes")
    baja()
    bus.emit(EventType.NOTICE, msg="despues")

    assert len(recibidos) == 1


def test_un_suscriptor_roto_no_tumba_el_experimento():
    """El motor es lo que importa; la interfaz es accesoria. Si un widget
    de la TUI lanza, el combate debe continuar."""
    bus = EventBus()
    buenos: list[Event] = []

    def roto(e: Event) -> None:
        raise RuntimeError("widget mal escrito")

    bus.subscribe(roto)
    bus.subscribe(buenos.append)

    bus.emit(EventType.NOTICE, msg="sigue viva")

    assert len(bus.events) == 1
    assert len(buenos) == 1


def test_events_of_filtra_por_tipo():
    bus = EventBus()
    bus.emit(EventType.LLM_CALL_FINISHED, total_tokens=10)
    bus.emit(EventType.TOOL_CALL_FINISHED, tool_name="calculator")
    bus.emit(EventType.LLM_CALL_FINISHED, total_tokens=20)

    solo_llm = bus.events_of(EventType.LLM_CALL_FINISHED)
    assert len(solo_llm) == 2


# ===================================================================
# Persistencia y REPLAY
# ===================================================================


def test_ida_y_vuelta_por_jsonl(tmp_path):
    bus = EventBus(run_id="r1")
    bus.emit(EventType.RUN_STARTED, architecture="multiagent", task_id="DOC-H1")
    bus.emit(EventType.ROLE_ENTER, role="planner")
    bus.emit(EventType.PLAN_CREATED, plan=["a", "b"])
    bus.emit(EventType.RUN_FINISHED)

    destino = tmp_path / "combate.jsonl"
    write_events(destino, bus.events)
    recuperados = read_events(destino)

    assert len(recuperados) == len(bus.events)
    for original, leido in zip(bus.events, recuperados):
        assert leido.seq == original.seq
        assert leido.type is original.type
        assert leido.run_id == original.run_id
        assert leido.payload == original.payload
        assert leido.t == pytest.approx(original.t)


def test_el_sink_escribe_mientras_el_combate_ocurre(tmp_path):
    """El JSONL debe servir para REPLAY incluso si el proceso muere a
    mitad del combate: por eso se escribe y se vacía en cada evento."""
    destino = tmp_path / "vivo.jsonl"
    bus = EventBus(run_id="r2", sink_path=destino)

    bus.emit(EventType.RUN_STARTED, architecture="react", task_id="MATH-E1")
    # Sin cerrar el bus, el archivo ya debe tener contenido legible.
    assert destino.exists()
    lineas = destino.read_text(encoding="utf-8").strip().splitlines()
    assert len(lineas) == 1
    assert json.loads(lineas[0])["type"] == "run_started"

    bus.emit(EventType.RUN_FINISHED)
    bus.close()
    assert len(read_events(destino)) == 2


def test_read_events_tolera_una_ultima_linea_truncada(tmp_path):
    """Si el proceso murió escribiendo, es mejor reproducir lo que sí se
    guardó que perder el combate entero."""
    destino = tmp_path / "truncado.jsonl"
    bus = EventBus(run_id="r3")
    bus.emit(EventType.RUN_STARTED, architecture="baseline", task_id="MATH-E2")
    bus.emit(EventType.RUN_FINISHED)
    write_events(destino, bus.events)

    with destino.open("a", encoding="utf-8") as fh:
        fh.write('{"seq": 2, "type": "run_fin')  # cortado a media escritura

    recuperados = read_events(destino)
    assert len(recuperados) == 2  # los dos buenos, el roto descartado


def test_read_events_falla_con_mensaje_claro_si_no_hay_archivo(tmp_path):
    with pytest.raises(FileNotFoundError, match="REPLAY"):
        read_events(tmp_path / "no-existe.jsonl")


def test_replay_preserva_el_orden_y_los_datos():
    bus = EventBus(run_id="r4")
    for i in range(6):
        bus.emit(EventType.NOTICE, i=i)

    reproducidos = list(replay(list(bus.events), sleep=lambda s: None))

    assert [e.payload["i"] for e in reproducidos] == [0, 1, 2, 3, 4, 5]
    assert [e.seq for e in reproducidos] == [0, 1, 2, 3, 4, 5]


def test_replay_respeta_el_ritmo_original():
    """Las pausas reproducidas deben corresponder a los intervalos reales
    del combate, no a un ritmo inventado."""
    eventos = [
        Event(seq=0, t=0.0, wall="", type=EventType.NOTICE, run_id="r"),
        Event(seq=1, t=0.5, wall="", type=EventType.NOTICE, run_id="r"),
        Event(seq=2, t=1.25, wall="", type=EventType.NOTICE, run_id="r"),
    ]
    pausas: list[float] = []
    list(replay(eventos, sleep=pausas.append))

    assert pausas == pytest.approx([0.5, 0.75])


def test_replay_acelera_con_speed():
    eventos = [
        Event(seq=0, t=0.0, wall="", type=EventType.NOTICE, run_id="r"),
        Event(seq=1, t=2.0, wall="", type=EventType.NOTICE, run_id="r"),
    ]
    pausas: list[float] = []
    list(replay(eventos, speed=4.0, sleep=pausas.append))
    assert pausas == pytest.approx([0.5])


def test_replay_recorta_las_esperas_eternas():
    """Una espera real de 40 s de la API es fiel pero mata la ponencia. Se
    recorta el RITMO; el orden y los datos quedan intactos."""
    eventos = [
        Event(seq=0, t=0.0, wall="", type=EventType.NOTICE, run_id="r"),
        Event(seq=1, t=40.0, wall="", type=EventType.NOTICE, run_id="r"),
    ]
    pausas: list[float] = []
    reproducidos = list(replay(eventos, max_gap=2.0, sleep=pausas.append))

    assert pausas == pytest.approx([2.0])
    assert len(reproducidos) == 2  # no se perdió ningún evento


def test_replay_rechaza_una_velocidad_invalida():
    with pytest.raises(ValueError, match="speed"):
        list(replay([], speed=0))


# ===================================================================
# El reductor de estado: una sola verdad
# ===================================================================


def _combate_completo() -> EventBus:
    """Un combate del multiagente con todos los elementos que la TUI
    necesita mostrar."""
    bus = EventBus(run_id="combate")
    bus.emit(EventType.RUN_STARTED, architecture="multiagent", task_id="MULTI-H1")

    bus.emit(EventType.ROLE_ENTER, role="planner")
    bus.emit(EventType.LLM_CALL_FINISHED, total_tokens=900, cost_usd=0.0004)
    bus.emit(EventType.PLAN_CREATED, plan=["sumar paradas", "calcular", "mapear banda"])
    bus.emit(EventType.ROLE_EXIT, role="planner")

    bus.emit(EventType.ROLE_ENTER, role="executor")
    bus.emit(EventType.TOOL_CALL_FINISHED, tool_name="query_data")
    bus.emit(EventType.TOOL_CALL_FINISHED, tool_name="calculator")
    bus.emit(EventType.TOOL_CALL_FINISHED, tool_name="query_data")
    bus.emit(EventType.LLM_CALL_FINISHED, total_tokens=1500, cost_usd=0.0007)
    bus.emit(EventType.ROLE_EXIT, role="executor")

    bus.emit(EventType.ROLE_ENTER, role="verifier")
    bus.emit(EventType.LLM_CALL_FINISHED, total_tokens=600, cost_usd=0.0003)
    bus.emit(EventType.CORRECTION_REQUESTED, why="falta mapear a la banda")
    bus.emit(EventType.ROLE_EXIT, role="verifier")

    bus.emit(EventType.ANSWER_SUBMITTED, answer="10")
    bus.emit(EventType.EVALUATED, correct=True)
    bus.emit(EventType.TERMINATED, reason="success")
    bus.emit(EventType.RUN_FINISHED)
    return bus


def test_el_estado_se_reconstruye_desde_los_eventos():
    estado = CombatState.from_events(_combate_completo().events)

    assert estado.architecture == "multiagent"
    assert estado.task_id == "MULTI-H1"
    assert estado.llm_calls == 3
    assert estado.tokens_used == 3000
    assert estado.cost_usd == pytest.approx(0.0014)
    assert estado.tools_used == {"query_data": 2, "calculator": 1}
    assert estado.plan == ["sumar paradas", "calcular", "mapear banda"]
    assert estado.corrections_requested == 1
    assert estado.answer == "10"
    assert estado.correct is True
    assert estado.termination == "success"
    assert estado.finished is True


def test_el_rol_actual_se_limpia_al_salir():
    """El indicador de planificación/ejecución/verificación debe apagarse
    cuando el rol termina, no quedarse encendido."""
    bus = EventBus()
    bus.emit(EventType.ROLE_ENTER, role="verifier")
    estado = CombatState.from_events(bus.events)
    assert estado.current_role == "verifier"

    bus.emit(EventType.ROLE_EXIT, role="verifier")
    estado = CombatState.from_events(bus.events)
    assert estado.current_role is None


def test_el_estado_en_vivo_y_el_de_replay_coinciden(tmp_path):
    """La promesa central: el mismo reductor para LIVE y para REPLAY, así
    que no puede haber dos versiones de lo que ocurrió."""
    bus = _combate_completo()

    en_vivo = CombatState.from_events(bus.events)

    destino = tmp_path / "c.jsonl"
    write_events(destino, bus.events)
    desde_disco = CombatState.from_events(read_events(destino))

    assert en_vivo.llm_calls == desde_disco.llm_calls
    assert en_vivo.tokens_used == desde_disco.tokens_used
    assert en_vivo.cost_usd == pytest.approx(desde_disco.cost_usd)
    assert en_vivo.tools_used == desde_disco.tools_used
    assert en_vivo.plan == desde_disco.plan
    assert en_vivo.corrections_requested == desde_disco.corrections_requested
    assert en_vivo.answer == desde_disco.answer
    assert en_vivo.correct == desde_disco.correct
    assert en_vivo.termination == desde_disco.termination
    assert en_vivo.finished == desde_disco.finished


def test_el_estado_es_aplicable_evento_a_evento():
    """La TUI en LIVE alimenta el estado de a un evento. Debe dar lo mismo
    que aplicarlos todos de golpe."""
    eventos = _combate_completo().events

    incremental = CombatState()
    for e in eventos:
        incremental.apply(e)

    de_golpe = CombatState.from_events(eventos)

    assert incremental.llm_calls == de_golpe.llm_calls
    assert incremental.tokens_used == de_golpe.tokens_used
    assert incremental.tools_used == de_golpe.tools_used
    assert incremental.termination == de_golpe.termination


def test_un_combate_sin_terminar_no_se_marca_como_finalizado():
    """Si el proceso murió a mitad, el estado debe decirlo: `finished` en
    False y `termination` en None. No se inventa un final."""
    bus = EventBus()
    bus.emit(EventType.RUN_STARTED, architecture="react", task_id="MATH-H1")
    bus.emit(EventType.LLM_CALL_FINISHED, total_tokens=500, cost_usd=0.0002)

    estado = CombatState.from_events(bus.events)
    assert estado.finished is False
    assert estado.termination is None
    assert estado.correct is None
    assert estado.llm_calls == 1  # lo que sí pasó, se conserva
