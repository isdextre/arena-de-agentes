"""
Coherencia de la configuración y exactitud del cálculo de costos.

El costo es la mitad de la tesis de la ponencia ("a qué costo gana"). Si
`call_cost_usd` se equivoca, todo el análisis de Pareto sobre
(exactitud, costo) se equivoca con él.
"""

from __future__ import annotations

import pytest

import config
from config import Architecture, Mode, Role, Termination


# ===================================================================
# Coherencia interna
# ===================================================================


def test_la_configuracion_es_coherente():
    config.validate()


def test_el_tope_no_excede_el_credito():
    assert config.SPEND_CAP_USD <= config.TOTAL_CREDIT_USD


def test_el_diseno_da_exactamente_1200_ejecuciones():
    assert config.N_TASKS == 30
    assert config.N_REPETITIONS == 10
    assert config.N_ARCHITECTURES == 4
    assert config.N_RUNS_FULL == 1200


def test_los_tres_techos_son_positivos():
    assert config.MAX_LLM_CALLS == 15
    assert config.MAX_TOKENS == 8000
    assert config.MAX_SECONDS == 120.0


def test_validate_detecta_un_tope_mayor_que_el_credito(monkeypatch):
    monkeypatch.setattr(config, "SPEND_CAP_USD", 9.99)
    with pytest.raises(ValueError, match="excede TOTAL_CREDIT_USD"):
        config.validate()


def test_validate_detecta_un_alpha_invalido(monkeypatch):
    monkeypatch.setattr(config, "ALPHA", 1.5)
    with pytest.raises(ValueError, match="ALPHA"):
        config.validate()


# ===================================================================
# Cálculo de costos
# ===================================================================


def test_costo_de_una_llamada_simple():
    # 1M de entrada + 1M de salida a los precios declarados.
    costo = config.call_cost_usd(input_tokens=1_000_000, output_tokens=1_000_000)
    assert costo == pytest.approx(0.10 + 0.50)


def test_la_cache_abarata_la_entrada():
    sin_cache = config.call_cost_usd(input_tokens=1_000_000, output_tokens=0)
    con_cache = config.call_cost_usd(
        input_tokens=1_000_000, output_tokens=0, cached_input_tokens=1_000_000
    )
    assert sin_cache == pytest.approx(0.10)
    assert con_cache == pytest.approx(0.01)
    assert con_cache < sin_cache


def test_la_cache_parcial_se_cobra_en_dos_tramos():
    costo = config.call_cost_usd(
        input_tokens=1_000_000, output_tokens=0, cached_input_tokens=400_000
    )
    esperado = (600_000 * 0.10 + 400_000 * 0.01) / 1_000_000
    assert costo == pytest.approx(esperado)


def test_la_cache_no_puede_exceder_la_entrada():
    """La entrada cacheada es un SUBCONJUNTO de la entrada. Si el mapeo del
    proveedor dice lo contrario, hay que revisarlo antes de confiar en el
    costo, no normalizarlo en silencio."""
    with pytest.raises(ValueError, match="no puede exceder"):
        config.call_cost_usd(
            input_tokens=100, output_tokens=0, cached_input_tokens=500
        )


def test_el_costo_de_cero_tokens_es_cero():
    assert config.call_cost_usd(0, 0) == 0.0


def test_la_salida_es_cinco_veces_mas_cara_que_la_entrada():
    """Relación que gobierna la estrategia: hablar mucho cuesta cinco veces
    más que leer mucho. Si los precios cambian, este test lo documenta."""
    entrada = config.call_cost_usd(input_tokens=1000, output_tokens=0)
    salida = config.call_cost_usd(input_tokens=0, output_tokens=1000)
    assert salida == pytest.approx(entrada * 5)


def test_temperature_esta_registrado_como_incompatible():
    """Condición 2 del combate: omitir `temperature` si es incompatible y
    DEJARLO REGISTRADO.

    Verificado contra la API real el 2026-12-10: gpt-6-luna responde
    BadRequestError 400 'Unsupported parameter'. Si alguien "arregla" esto
    poniendo TEMPERATURE_SUPPORTED = True sin volver a probar contra la
    API, el benchmark fallaría en la llamada 1 de 4,800.
    """
    assert config.TEMPERATURE_SUPPORTED is False
    assert config.TEMPERATURE is None

    nota = config.TEMPERATURE_OMISSION_NOTE.lower()
    assert "temperature" in nota
    assert "2026-12-10" in nota, "la nota debe decir cuándo se verificó"
    assert "reasoning effort" in nota, "debe decir qué controla el temperamento"


def test_el_mapeo_del_usage_corresponde_a_la_api_real():
    """El mapeo se obtuvo sondeando la API, no leyendo documentación.

    Si cambia la forma de `usage`, `llm_client.py` leería campos
    inexistentes y contaría cero tokens: el costo reportado sería 0 y el
    análisis de Pareto quedaría sin sentido.
    """
    m = config.USAGE_FIELD_MAP

    assert m["input_tokens"] == "input_tokens"
    assert m["output_tokens"] == "output_tokens"
    assert m["cached_input_tokens"] == "input_tokens_details.cached_tokens"
    assert m["reasoning_tokens"] == "output_tokens_details.reasoning_tokens"
    assert m["cache_write_tokens"] == "input_tokens_details.cache_write_tokens"


def test_el_total_observado_es_entrada_mas_salida():
    """Réplica del `usage` real devuelto por gpt-6-luna en el sondeo del
    2026-12-10: input 23, output 56 (de los cuales 46 de razonamiento),
    total 79.

    Confirma que total_tokens NO incluye los de razonamiento por separado.
    """
    input_tokens, output_tokens, reasoning_tokens, total = 23, 56, 46, 79

    assert input_tokens + output_tokens == total
    assert reasoning_tokens <= output_tokens
    # El error que este test previene: sumar el razonamiento aparte.
    assert input_tokens + output_tokens + reasoning_tokens != total


def test_el_hueco_de_precio_de_escritura_de_cache_esta_declarado():
    """El sondeo reveló `cache_write_tokens`, una dimensión de precio que
    no está en la tabla que tenemos.

    No se inventa un precio: se declara el hueco. Si en el benchmark
    aparecen valores distintos de cero, el costo reportado es una cota
    inferior y hay que decirlo así.
    """
    assert config.CACHE_WRITE_PRICING_UNKNOWN is True
    assert config.PRICE_CACHE_WRITE_PER_M is None, (
        "si se consigue el precio real de escritura de caché, hay que "
        "actualizar call_cost_usd y bajar esta bandera en el mismo commit"
    )


def test_los_tokens_de_razonamiento_no_se_cuentan_dos_veces():
    """Regla de honestidad: los tokens de razonamiento YA están dentro de
    los de salida. `call_cost_usd` no tiene parámetro para ellos, y eso es
    intencional: no hay forma de sumarlos por accidente."""
    import inspect

    firma = inspect.signature(config.call_cost_usd)
    assert "reasoning_tokens" not in firma.parameters, (
        "call_cost_usd no debe aceptar reasoning_tokens: invitaría a "
        "sumarlos al costo y duplicaría el gasto reportado."
    )


def test_el_costo_estimado_del_experimento_cabe_en_el_tope():
    """Verificación de orden de magnitud de la estimación del brief:
    ~4,800 llamadas, USD 1.50–3.00.

    Se modela una llamada media generosa y se comprueba que el total
    estimado quede por debajo del tope. No es una promesa de costo: es un
    chequeo de que la aritmética del plan es consistente."""
    n_llamadas = 4_800
    # Llamada media: el techo son 8,000 tokens por ejecución repartidos
    # entre ~4 llamadas, así que ~2,000 tokens por llamada.
    por_llamada = config.call_cost_usd(input_tokens=1_600, output_tokens=400)
    total = n_llamadas * por_llamada

    assert total < config.SPEND_CAP_USD, (
        f"la estimación (${total:.2f}) no cabe en el tope "
        f"(${config.SPEND_CAP_USD:.2f})"
    )
    # Y debe caer en el rango declarado en el brief, o el brief miente.
    assert 0.50 <= total <= 3.00, f"estimación fuera del rango declarado: ${total:.2f}"


# ===================================================================
# Enumeraciones y etiquetas
# ===================================================================


def test_hay_exactamente_cuatro_competidores():
    assert len(Architecture) == 4
    assert len(Architecture) == config.N_ARCHITECTURES


def test_solo_baseline_pelea_sin_herramientas():
    """Condición 4 del combate."""
    assert Architecture.BASELINE not in config.ARCHITECTURES_WITH_TOOLS
    assert len(config.ARCHITECTURES_WITH_TOOLS) == 3
    for arq in Architecture:
        if arq is not Architecture.BASELINE:
            assert arq in config.ARCHITECTURES_WITH_TOOLS


def test_hay_tres_herramientas_identicas_para_los_agentes():
    assert len(config.TOOL_NAMES) == 3
    assert set(config.TOOL_NAMES) == {"calculator", "read_document", "query_data"}


def test_el_multiagente_tiene_tres_roles():
    assert len(Role) == 3


@pytest.mark.parametrize("arq", list(Architecture))
def test_cada_competidor_tiene_etiqueta_color_y_lema(arq):
    assert arq in config.ARCHITECTURE_LABELS
    assert arq in config.ARCHITECTURE_COLORS
    assert arq in config.ARCHITECTURE_TAGLINES
    assert config.ARCHITECTURE_COLORS[arq].startswith("#")


def test_los_colores_de_los_competidores_son_distinguibles():
    """El público debe reconocer al peleador por su color sin leer la
    leyenda: cuatro colores distintos, obligatorio."""
    colores = list(config.ARCHITECTURE_COLORS.values())
    assert len(set(colores)) == len(colores), "hay dos competidores del mismo color"


@pytest.mark.parametrize("herramienta", config.TOOL_NAMES)
def test_cada_herramienta_tiene_etiqueta_e_icono(herramienta):
    assert herramienta in config.TOOL_LABELS
    assert herramienta in config.TOOL_ICONS
    # Icono de un solo carácter: los medidores de la TUI asumen ancho fijo.
    assert len(config.TOOL_ICONS[herramienta]) == 1


# ===================================================================
# Motivos de finalización
# ===================================================================


def test_estan_los_nueve_motivos_de_finalizacion():
    """Regla de honestidad: no se oculta ninguna ejecución fallida. Los
    nueve motivos del brief deben existir."""
    esperados = {
        "success",
        "incorrect_answer",
        "max_calls",
        "token_budget_exceeded",
        "timeout",
        "tool_error",
        "api_error",
        "invalid_response",
        "spend_cap_reached",
    }
    assert {t.value for t in Termination} == esperados


def test_solo_success_cuenta_como_acierto():
    assert config.TERMINATION_IS_CORRECT == frozenset({Termination.SUCCESS})
    assert Termination.INCORRECT_ANSWER not in config.TERMINATION_IS_CORRECT
    assert Termination.TIMEOUT not in config.TERMINATION_IS_CORRECT


@pytest.mark.parametrize("motivo", list(Termination))
def test_cada_motivo_tiene_etiqueta_legible(motivo):
    assert motivo in config.TERMINATION_LABELS
    assert config.TERMINATION_LABELS[motivo].strip()


# ===================================================================
# Modos
# ===================================================================


def test_estan_los_cuatro_modos():
    assert {m.value for m in Mode} == {"live", "replay", "benchmark", "pilot"}


def test_replay_no_puede_gastar_credito():
    """REPLAY reproduce eventos guardados. Si pudiera gastar, dejaría de
    ser gratis y la demo de la ponencia costaría dinero."""
    assert Mode.REPLAY not in config.MODES_THAT_SPEND
    assert Mode.LIVE in config.MODES_THAT_SPEND
    assert Mode.BENCHMARK in config.MODES_THAT_SPEND
    assert Mode.PILOT in config.MODES_THAT_SPEND


@pytest.mark.parametrize("modo", list(Mode))
def test_cada_modo_tiene_etiqueta_y_descripcion(modo):
    assert modo in config.MODE_LABELS
    assert len(config.MODE_DESCRIPTIONS[modo]) > 15


# ===================================================================
# Regla de decisión pre-registrada
# ===================================================================


def test_la_regla_de_decision_esta_pre_registrada():
    assert config.ALPHA == 0.05
    assert config.MULTIPLE_COMPARISON_CORRECTION == "holm"
    assert config.MIN_RISK_DIFFERENCE_PP == 5.0
    assert config.BOOTSTRAP_CLUSTER_BY == "task_id"


def test_el_texto_de_la_regla_menciona_sus_dos_condiciones():
    texto = config.DECISION_RULE_TEXT.lower()
    assert "holm" in texto
    assert "0.05" in texto
    assert "5 puntos" in texto
    assert "no concluyente" in texto


def test_la_advertencia_sobre_baseline_esta_declarada():
    """Baseline vs agentes mide herramientas + orquestación, no la
    arquitectura sola. La advertencia debe viajar con los resultados."""
    texto = config.BASELINE_CAVEAT.lower()
    assert "conjunto" in texto
    assert "herramientas" in texto


# ===================================================================
# La clave de API nunca se expone
# ===================================================================


def test_api_key_present_devuelve_un_booleano_no_la_clave(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secreto-que-no-debe-salir")
    resultado = config.api_key_present()
    assert resultado is True
    assert isinstance(resultado, bool)


def test_api_key_present_es_falso_si_esta_vacia(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    assert config.api_key_present() is False


def test_require_api_key_falla_con_instrucciones_si_no_hay_clave(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError) as exc:
        config.require_api_key()
    mensaje = str(exc.value)
    assert ".env" in mensaje
    assert ".gitignore" in mensaje


def test_require_api_key_es_el_unico_que_devuelve_la_clave(monkeypatch):
    """`require_api_key` existe para construir el cliente y devuelve la
    clave. `api_key_present` solo responde si existe: es lo que consulta la
    TUI para habilitar los modos que gastan, y nunca debe entregar el
    valor."""
    clave = "sk-super-secreto-12345"
    monkeypatch.setenv("OPENAI_API_KEY", clave)

    assert config.require_api_key() == clave

    presente = config.api_key_present()
    assert presente is True
    assert type(presente) is bool, "api_key_present debe devolver un bool, no la clave"


def test_la_clave_no_aparece_en_el_repr_de_la_configuracion(monkeypatch):
    """La TUI y los logs muestran estado de configuración. Si la clave se
    colara en un repr, acabaría en una captura de pantalla de la ponencia."""
    clave = "sk-no-debe-salir-en-pantalla"
    monkeypatch.setenv("OPENAI_API_KEY", clave)

    assert clave not in repr(config.PALETTE)
    assert clave not in config.DECISION_RULE_TEXT
    assert clave not in config.BASELINE_CAVEAT
    # Ningún atributo de módulo en mayúsculas debe contener la clave.
    for nombre in dir(config):
        if nombre.isupper():
            assert clave not in repr(getattr(config, nombre)), (
                f"config.{nombre} contiene la clave de API"
            )


# ===================================================================
# Paleta
# ===================================================================


def test_la_paleta_tiene_los_seis_colores_de_la_identidad():
    p = config.PALETTE
    assert p.crema == "#F4EFE5"
    assert p.coral == "#F17B50"
    assert p.carbon == "#33312D"
    assert p.azul == "#7796AE"
    assert p.oliva == "#92996D"
    assert p.rosado == "#EDB5B8"


def test_los_colores_de_los_medidores_salen_de_la_paleta():
    """La TUI no inventa colores fuera de la identidad visual."""
    de_la_paleta = set(vars(config.PALETTE).values())
    for nombre, color in config.METER_COLORS.items():
        assert color in de_la_paleta, f"el medidor '{nombre}' usa un color ajeno"
    for arq, color in config.ARCHITECTURE_COLORS.items():
        assert color in de_la_paleta, f"el competidor '{arq}' usa un color ajeno"
