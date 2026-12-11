"""
Verificación independiente de las 30 respuestas correctas.

Este archivo es el auditor del juez. Cada test RECALCULA una respuesta
desde cero y la compara con lo que declara `benchmark.py`. En ningún caso
lee `solution.expected` para derivar el valor: lo computa por su cuenta y
luego compara.

Tres clases de verificación, según de dónde sale la respuesta:

  * Aritmética pura (MATH-*, y la aritmética de DOC-*/CONTRA-*):
    se recalcula con operaciones de Python sobre los literales del
    enunciado o del documento.

  * Respaldo documental (DOC-*, CONTRA-*):
    además de la aritmética, se verifica que las cifras que la sustentan
    aparezcan efectivamente en el texto del documento. Una respuesta que
    el documento no respalda es una respuesta inventada, aunque la
    aritmética cierre.

  * Derivadas de datos (DATA-*, MULTI-*):
    se recalculan con Pandas desde los CSV congelados en `data/`.

Si alguien regenera los datasets con `--force`, estos tests fallan de
inmediato. Eso es intencional: es la alarma de desincronización.
"""

from __future__ import annotations

import re

import pytest

import benchmark as bm

TOL = 0.01  # tolerancia de las comparaciones del propio test


# ===================================================================
# Utilidades
# ===================================================================


def esperado(task_id: str) -> float | str:
    return bm.get_task(task_id).solution.expected


def seccion(doc_id: str, nombre: str) -> str:
    """Texto de una sección, con espacios normalizados para poder buscar
    cifras sin pelearse con la maquetación de las tablas."""
    texto = bm.DOCUMENTS[doc_id][nombre]
    return re.sub(r"\s+", " ", texto)


def documento_contiene(doc_id: str, nombre: str, *fragmentos: str) -> None:
    """Afirma que la sección respalda textualmente cada cifra citada."""
    texto = seccion(doc_id, nombre)
    for frag in fragmentos:
        assert frag in texto, (
            f"{doc_id}/{nombre} NO contiene '{frag}'. "
            f"La respuesta correcta no está respaldada por el documento."
        )


# ===================================================================
# Integridad de los datos congelados
# ===================================================================
# Si estos conteos cambian, toda respuesta DATA-*/MULTI-* queda sospechosa.


EXPECTED_SHAPES = {
    "ventas_sucursales": (63, 5),
    "sensores_planta": (180, 5),
    "empleados": (62, 6),
    "envios": (63, 7),
}


@pytest.mark.parametrize("ds_id,shape", EXPECTED_SHAPES.items())
def test_los_datasets_congelados_no_cambiaron(ds_id: str, shape: tuple[int, int]):
    df = bm.load_datasets()[ds_id]
    assert df.shape == shape, (
        f"{ds_id} tiene forma {df.shape}, se esperaba {shape}. "
        f"¿Se regeneraron los datos con --force? Las respuestas correctas de "
        f"las tareas DATA-* y MULTI-* ya no son válidas."
    )


def test_no_hay_valores_nulos_en_los_datasets():
    for ds_id, df in bm.load_datasets().items():
        assert not df.isna().any().any(), f"{ds_id} contiene nulos"


# ===================================================================
# 1. RAZONAMIENTO MATEMÁTICO
# ===================================================================


def test_math_e1():
    calculado = 47 * 128.50 + 23 * 215.00 + 9 * 340.75
    assert calculado == pytest.approx(6039.50 + 4945.00 + 3066.75)
    assert calculado == pytest.approx(esperado("MATH-E1"), abs=TOL)


def test_math_e2():
    calculado = 4250 - 18 * 12.5 + 310
    assert calculado == pytest.approx(esperado("MATH-E2"), abs=TOL)


def test_math_m1():
    base_con_descuento = 18400 * (1 - 0.07)
    assert base_con_descuento == pytest.approx(17112.0, abs=TOL)
    calculado = base_con_descuento * 1.18
    assert calculado == pytest.approx(esperado("MATH-M1"), abs=TOL)


def test_math_m2():
    minutos = 3 * 60
    calculado = minutos // 4 + minutos // 6 + minutos // 9
    assert (minutos // 4, minutos // 6, minutos // 9) == (45, 30, 20)
    assert calculado == esperado("MATH-M2")


def test_math_h1_cuota_frances():
    P, i, n = 60000.0, 0.0135, 24
    calculado = P * i / (1 - (1 + i) ** (-n))
    assert calculado == pytest.approx(esperado("MATH-H1"), abs=TOL)


def test_math_h1_la_cuota_amortiza_el_prestamo_a_cero():
    """Comprobación independiente de la fórmula: si la cuota es correcta,
    amortizar 24 veces debe dejar el saldo en cero."""
    P, i, n = 60000.0, 0.0135, 24
    cuota = float(esperado("MATH-H1"))

    saldo = P
    for _ in range(n):
        saldo = saldo * (1 + i) - cuota

    # Con la cuota redondeada a 2 decimales el cierre no es exacto, pero
    # debe quedar muy por debajo de un sol.
    assert abs(saldo) < 0.5, f"la cuota no amortiza el préstamo: saldo final {saldo:.4f}"


def test_math_h2_mezcla():
    total_kg, precio_a, precio_b, costo_total = 500, 22.0, 35.0, 13600.0
    # a + b = total_kg  y  precio_a*a + precio_b*b = costo_total
    b = (costo_total - precio_a * total_kg) / (precio_b - precio_a)
    a = total_kg - b

    # El sistema debe cerrar en ambas ecuaciones.
    assert a + b == pytest.approx(total_kg)
    assert precio_a * a + precio_b * b == pytest.approx(costo_total, abs=TOL)
    assert b == pytest.approx(esperado("MATH-H2"), abs=TOL)


# ===================================================================
# 2. COMPRENSIÓN DOCUMENTAL
# ===================================================================


def test_doc_e1_tarifa_alimentacion_categoria_b():
    documento_contiene("POL-VIA-2026", "tarifas_diarias", "85.00")
    assert esperado("DOC-E1") == pytest.approx(85.00, abs=TOL)


def test_doc_e2_filtro_de_aire_en_altura():
    documento_contiene("MAN-FLO-07", "intervalos", "Filtro de aire", "7,500 km")
    # El valor de operación normal debe estar presente como distractor real.
    documento_contiene("MAN-FLO-07", "intervalos", "15,000 km")
    assert esperado("DOC-E2") == 7500


def test_doc_m1_banda_de_credito_para_99_1():
    documento_contiene("CTR-NUBE-19", "penalidades", "de 99.00% a 99.49%", "10%")
    documento_contiene("CTR-NUBE-19", "niveles_servicio", "99.50%")

    # 99.1% incumple el SLA y cae en la primera banda.
    disponibilidad = 99.1
    assert disponibilidad < 99.50
    assert 99.00 <= disponibilidad <= 99.49
    assert esperado("DOC-M1") == 10


def test_doc_m2_dos_viajes_con_regla_de_noches():
    documento_contiene(
        "POL-VIA-2026", "tarifas_diarias", "110.00", "260.00", "65.00", "140.00"
    )
    documento_contiene("POL-VIA-2026", "tarifas_diarias", "días de viaje menos uno")

    def viaje(dias: int, alimentacion: float, hospedaje: float) -> float:
        noches = dias - 1
        return dias * alimentacion + noches * hospedaje

    calculado = viaje(4, 110.0, 260.0) + viaje(2, 65.0, 140.0)
    assert viaje(4, 110.0, 260.0) == pytest.approx(1220.0, abs=TOL)
    assert viaje(2, 65.0, 140.0) == pytest.approx(270.0, abs=TOL)
    assert calculado == pytest.approx(esperado("DOC-M2"), abs=TOL)

    # El error esperado (ignorar la regla de noches) debe dar algo distinto,
    # o la tarea no discriminaría.
    ingenuo = 4 * (110.0 + 260.0) + 2 * (65.0 + 140.0)
    assert abs(ingenuo - calculado) > 1.0


def test_doc_h1_hospedaje_mision_critica():
    documento_contiene("POL-VIA-2026", "tarifas_diarias", "260.00")
    documento_contiene("POL-VIA-2026", "excepciones", "treinta por ciento (30%)")
    documento_contiene("POL-VIA-2026", "excepciones", "NO aplica al tope de alimentación")

    dias = 6
    noches = dias - 1
    calculado = noches * 260.0 * 1.30
    assert noches == 5
    assert calculado == pytest.approx(esperado("DOC-H1"), abs=TOL)

    # Los dos errores esperados deben ser distinguibles de la respuesta.
    sin_regla_noches = dias * 260.0 * 1.30
    sin_excepcion = noches * 260.0
    assert abs(sin_regla_noches - calculado) > 1.0
    assert abs(sin_excepcion - calculado) > 1.0


def test_doc_h2_credito_total_con_tope():
    documento_contiene("CTR-NUBE-19", "penalidades", "de 98.00% a 98.99%", "25%")
    documento_contiene("CTR-NUBE-19", "penalidades", "inferior a 98.00%", "50%")
    documento_contiene("CTR-NUBE-19", "penalidades", "cuarenta por ciento (40%)")

    factura = 12000.0
    tope_mensual = factura * 0.40

    def credito(disponibilidad: float) -> float:
        if disponibilidad < 98.00:
            bruto = factura * 0.50
        elif disponibilidad <= 98.99:
            bruto = factura * 0.25
        elif disponibilidad <= 99.49:
            bruto = factura * 0.10
        else:
            bruto = 0.0
        return min(bruto, tope_mensual)

    marzo, abril = credito(98.4), credito(97.6)
    assert marzo == pytest.approx(3000.0, abs=TOL)
    assert abril == pytest.approx(4800.0, abs=TOL), "el tope del 40% debe morder en abril"
    assert marzo + abril == pytest.approx(esperado("DOC-H2"), abs=TOL)

    # Sin el tope daría 9000: la tarea discrimina.
    sin_tope = factura * 0.25 + factura * 0.50
    assert sin_tope == pytest.approx(9000.0, abs=TOL)
    assert abs(sin_tope - (marzo + abril)) > 1.0


# ===================================================================
# 3. ANÁLISIS DE DATOS  (recalculado con Pandas)
# ===================================================================


def test_data_e1_ingreso_total():
    df = bm.load_datasets()["ventas_sucursales"]
    calculado = round(float(df["ingreso"].sum()), 2)
    assert calculado == pytest.approx(esperado("DATA-E1"), abs=TOL)


def test_data_e2_conteo_entregados():
    df = bm.load_datasets()["envios"]
    calculado = int((df["estado"] == "entregado").sum())
    assert calculado == esperado("DATA-E2")
    # Debe ser un filtro real, no todas las filas.
    assert calculado < len(df)


def test_data_m1_sucursal_lider():
    df = bm.load_datasets()["ventas_sucursales"]
    por_sucursal = df.groupby("sucursal")["ingreso"].sum().sort_values(ascending=False)
    assert por_sucursal.index[0] == esperado("DATA-M1")

    # Sin empate ni cuasi-empate: el margen con el segundo supera el 5%.
    primero, segundo = por_sucursal.iloc[0], por_sucursal.iloc[1]
    assert (primero - segundo) / segundo > 0.05, "el liderazgo es demasiado estrecho"


def test_data_m2_temperatura_media_m03():
    df = bm.load_datasets()["sensores_planta"]
    sub = df[df["maquina"] == "M-03"]
    assert len(sub) == 30
    calculado = round(float(sub["temperatura_c"].mean()), 2)
    assert calculado == pytest.approx(esperado("DATA-M2"), abs=TOL)

    # El promedio global es distinto: omitir el filtro se detecta.
    global_ = round(float(df["temperatura_c"].mean()), 2)
    assert abs(global_ - calculado) > 1.0


def test_data_h1_costo_por_dia_minimo_con_umbral():
    df = bm.load_datasets()["envios"]
    conteos = df.groupby("transportista").size()
    elegibles = conteos[conteos >= 8].index

    metrica = {
        t: df.loc[df.transportista == t, "costo"].sum()
        / df.loc[df.transportista == t, "dias_entrega"].sum()
        for t in df["transportista"].unique()
    }

    calculado = round(min(metrica[t] for t in elegibles), 2)
    assert calculado == pytest.approx(esperado("DATA-H1"), abs=TOL)

    # El umbral de 8 debe cambiar la respuesta, o la tarea sería trivial.
    sin_umbral = round(min(metrica.values()), 2)
    assert sin_umbral != calculado, (
        "el umbral de 8 envíos no discrimina: la tarea no mide lo que pretende"
    )
    # Y debe haber al menos un transportista excluido.
    assert len(elegibles) < len(conteos)


def test_data_h2_rango_salarial_por_area():
    df = bm.load_datasets()["empleados"]
    sub = df[df["antiguedad_meses"] >= 24]
    promedios = sub.groupby("area")["salario"].mean()

    assert len(promedios) == 5, "alguna área quedó vacía tras el filtro"
    calculado = round(float(promedios.max() - promedios.min()), 2)
    assert calculado == pytest.approx(esperado("DATA-H2"), abs=TOL)

    # El filtro de antigüedad debe ser efectivo.
    assert len(sub) < len(df)


# ===================================================================
# 4. PROBLEMAS MULTIETAPA
# ===================================================================


def test_multi_e1_ingreso_cafes_especiales():
    documento_contiene("INF-Q3-2026", "ventas", "Cafés especiales", "31,200", "18.50")
    calculado = 31200 * 18.50
    assert calculado == pytest.approx(esperado("MULTI-E1"), abs=TOL)


def test_multi_e2_porcentaje_de_devueltos():
    df = bm.load_datasets()["envios"]
    devuelto = df.loc[df.estado == "devuelto", "costo"].sum()
    total = df["costo"].sum()
    calculado = round(devuelto / total * 100, 2)
    assert 0 < calculado < 100
    assert calculado == pytest.approx(esperado("MULTI-E2"), abs=TOL)


def test_multi_m1_cumplimiento_de_meta():
    documento_contiene("INF-Q3-2026", "ventas", "S/ 2,000,000")
    meta = 2_000_000.0

    df = bm.load_datasets()["ventas_sucursales"]
    real = float(df["ingreso"].sum())
    calculado = round(real / meta * 100, 2)
    assert calculado == pytest.approx(esperado("MULTI-M1"), abs=TOL)

    # El ingreso consolidado del documento es un distractor de otro alcance
    # y debe ser mayor que el retail del dataset (el retail es un subconjunto).
    documento_contiene("INF-Q3-2026", "ventas", "S/ 2,450,000")
    assert real < 2_450_000, (
        "el retail del dataset no puede superar el consolidado del informe: "
        "sería una contradicción no intencional"
    )


def test_multi_m2_maquinas_que_requieren_correctivo():
    documento_contiene("MAN-FLO-07", "registro", "MÁS DE 180 minutos")
    umbral = 180

    df = bm.load_datasets()["sensores_planta"]
    acumulado = df.groupby("maquina")["parada_min"].sum()
    calculado = int((acumulado > umbral).sum())
    assert calculado == esperado("MULTI-M2")

    # Ninguna máquina debe quedar pegada al umbral: evitaría discusiones
    # sobre si "más de 180" incluye 180.
    distancias = (acumulado - umbral).abs()
    assert distancias.min() > 10, (
        f"hay una máquina a {distancias.min()} minutos del umbral: borde ambiguo"
    )


def test_multi_h1_disponibilidad_y_banda_de_credito():
    documento_contiene("CTR-NUBE-19", "penalidades", "de 99.00% a 99.49%", "10%")

    df = bm.load_datasets()["sensores_planta"]
    parada = int(df.loc[df.maquina == "M-05", "parada_min"].sum())
    total_min = 30 * 24 * 60
    disponibilidad = (total_min - parada) / total_min * 100

    # La banda y el crédito resultante.
    assert 99.00 <= disponibilidad <= 99.49, f"disponibilidad {disponibilidad:.4f}% fuera de banda"
    assert esperado("MULTI-H1") == 10

    # Margen a los bordes de la banda, para que el redondeo no decida.
    assert disponibilidad - 99.00 > 0.05
    assert 99.49 - disponibilidad > 0.05


def test_multi_h2_alimentacion_del_area_comercial():
    documento_contiene("POL-VIA-2026", "tarifas_diarias", "85.00")

    df = bm.load_datasets()["empleados"]
    n_comercial = int((df["area"] == "Comercial").sum())
    assert n_comercial == 14

    calculado = n_comercial * 3 * 85.0
    assert calculado == pytest.approx(esperado("MULTI-H2"), abs=TOL)


# ===================================================================
# 5. INFORMACIÓN CONTRADICTORIA
# ===================================================================


def test_contra_e1_las_cifras_no_son_consistentes():
    documento_contiene("ACT-INF-2026", "acta_enero", "S/ 480,000")
    documento_contiene("ACT-INF-2026", "anexo_presupuesto", "S/ 520,000")

    # La contradicción debe existir de verdad en el documento.
    assert 480_000 != 520_000
    assert esperado("CONTRA-E1") == "no"


def test_contra_e2_diferencia_entre_montos():
    calculado = abs(520_000 - 480_000)
    assert calculado == pytest.approx(esperado("CONTRA-E2"), abs=TOL)


def test_contra_m1_presupuesto_vigente_por_precedencia():
    # La regla de precedencia vive en una sección distinta de las dos cifras.
    documento_contiene(
        "ACT-INF-2026", "acta_marzo", "PREVALECE LA CIFRA DEL ANEXO DE PRESUPUESTO"
    )
    documento_contiene("ACT-INF-2026", "anexo_presupuesto", "VERSIÓN VIGENTE v2")
    documento_contiene("ACT-INF-2026", "anexo_presupuesto", "S/ 520,000")

    assert esperado("CONTRA-M1") == pytest.approx(520_000.0, abs=TOL)
    # Y debe diferir del monto del acta, o no habría nada que resolver.
    assert esperado("CONTRA-M1") != 480_000.0


def test_contra_m2_margen_reportado_vs_recalculado():
    documento_contiene("INF-Q3-2026", "resumen", "34%")
    documento_contiene("INF-Q3-2026", "ventas", "S/ 2,450,000")
    documento_contiene("INF-Q3-2026", "costos", "S/ 1,680,350")

    ingreso, costo_ventas = 2_450_000.0, 1_680_350.0
    margen_real = (ingreso - costo_ventas) / ingreso * 100
    calculado = round(abs(34.0 - margen_real), 2)

    assert margen_real == pytest.approx(31.414286, abs=1e-4)
    assert calculado == pytest.approx(esperado("CONTRA-M2"), abs=TOL)

    # La sección de proyecciones repite la cifra incorrecta a propósito.
    documento_contiene("INF-Q3-2026", "proyecciones", "34%")


def test_contra_h1_sucursales_informe_vs_datos():
    documento_contiene("INF-Q3-2026", "ventas", "9 SUCURSALES ACTIVAS")
    afirmado = 9

    df = bm.load_datasets()["ventas_sucursales"]
    observado = int(df["sucursal"].nunique())
    assert observado == 7

    calculado = abs(afirmado - observado)
    assert calculado == esperado("CONTRA-H1")


def test_contra_h2_jerarquia_normativa():
    # Las dos cifras en conflicto, en dos documentos distintos.
    documento_contiene("POL-VIA-2026", "tarifas_diarias", "260.00")
    documento_contiene("ACT-INF-2026", "acta_junio", "S/ 300.00")

    # La regla de jerarquía y la condición negativa que la resuelve.
    documento_contiene("ACT-INF-2026", "acta_junio", "POL-VIA-2026 PREVALECE")
    documento_contiene("ACT-INF-2026", "acta_junio", "NO SE APROBÓ NINGUNA EXCEPCIÓN")

    assert esperado("CONTRA-H2") == pytest.approx(260.00, abs=TOL)
    # El distractor debe ser distinto, o la tarea no discriminaría.
    assert esperado("CONTRA-H2") != 300.00


# ===================================================================
# Cobertura: ningún test de respuesta puede faltar
# ===================================================================


def test_las_30_tareas_tienen_su_test_de_respuesta():
    """Guardia contra el olvido: si se agrega una tarea sin verificar su
    respuesta, este test lo delata."""
    import inspect
    import sys

    fuente = inspect.getsource(sys.modules[__name__])

    faltantes = []
    for task in bm.TASKS:
        # MATH-E1 -> se espera que aparezca como "MATH-E1" en algún test.
        if f'"{task.task_id}"' not in fuente:
            faltantes.append(task.task_id)

    assert faltantes == [], f"tareas sin verificación de respuesta: {faltantes}"
