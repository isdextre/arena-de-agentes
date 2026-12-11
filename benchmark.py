"""
benchmark.py — las 30 tareas del combate y sus datos sintéticos.

Diseño
------
    5 categorías  x  3 dificultades  x  2 variantes  =  30 tareas

    razonamiento matemático      MATH-*
    comprensión documental       DOC-*
    análisis de datos            DATA-*
    problemas multietapa         MULTI-*
    información contradictoria   CONTRA-*

Regla de aislamiento de respuestas
----------------------------------
La respuesta correcta vive en `Task.solution`. Ese campo NUNCA se serializa
hacia el modelo: lo único que viaja al LLM es lo que devuelve
`Task.agent_view()`. El verificador interno del multiagente tampoco lo ve:
recibe exactamente el mismo `agent_view()` que el resto.

`tests/test_answer_isolation.py` convierte esa regla en una prueba
ejecutable, para que no dependa de la buena voluntad de quien escriba el
siguiente agente.

Procedencia de las respuestas correctas
---------------------------------------
Ninguna respuesta de este archivo fue escrita a mano "a ojo".

  * Tareas MATH-* y las aritméticas de DOC-*/CONTRA-*: recalculadas de forma
    independiente en `tests/test_benchmark_answers.py`.
  * Tareas DATA-* y MULTI-*: derivadas de los CSV congelados en `data/`.
    El mismo test las recalcula con Pandas desde cero y compara.

Si alguien regenera los datasets con `--force`, los tests fallan de
inmediato en vez de dejar respuestas desincronizadas en silencio.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

Category = Literal["math", "doc", "data", "multistep", "contradiction"]
Difficulty = Literal["easy", "medium", "hard"]
EvalMethod = Literal["numeric", "normalized_string"]

CATEGORIES: tuple[Category, ...] = ("math", "doc", "data", "multistep", "contradiction")
DIFFICULTIES: tuple[Difficulty, ...] = ("easy", "medium", "hard")

CATEGORY_LABELS: dict[str, str] = {
    "math": "Razonamiento matemático",
    "doc": "Comprensión documental",
    "data": "Análisis de datos",
    "multistep": "Problemas multietapa",
    "contradiction": "Información contradictoria",
}

DIFFICULTY_LABELS: dict[str, str] = {
    "easy": "Fácil",
    "medium": "Intermedia",
    "hard": "Difícil",
}


# ===================================================================
# DOCUMENTOS SINTÉTICOS
# ===================================================================
# Diccionario: doc_id -> {nombre_de_seccion: texto}.
# `read_document` sirve estas secciones. Son de solo lectura y no hay
# ninguna otra vía para que un agente los consulte.
#
# Todos los documentos son ficticios. Cualquier parecido con una política
# de viáticos real es mala suerte del lector.
# ===================================================================

DOCUMENT_TITLES: dict[str, str] = {
    "POL-VIA-2026": "Política de Viáticos y Reembolsos 2026",
    "MAN-FLO-07": "Manual de Mantenimiento de Flota, revisión 07",
    "CTR-NUBE-19": "Contrato de Servicios de Nube CTR-NUBE-19",
    "INF-Q3-2026": "Informe Trimestral Q3 2026 — Cafetería Andina S.A.C.",
    "ACT-INF-2026": "Actas del Comité de Infraestructura 2026",
}

DOCUMENTS: dict[str, dict[str, str]] = {
    # ---------------------------------------------------------------
    "POL-VIA-2026": {
        "alcance": (
            "POLÍTICA DE VIÁTICOS Y REEMBOLSOS 2026 (POL-VIA-2026)\n"
            "Sección 1 — Alcance\n\n"
            "Esta política aplica a todo el personal en relación de dependencia que "
            "realice viajes de trabajo dentro del territorio nacional, cualquiera sea "
            "su nivel jerárquico. Los viajes internacionales se rigen por la política "
            "POL-VIA-INT-2025, que no forma parte de este documento.\n\n"
            "Las ciudades de destino se clasifican en tres categorías (A, B y C) según "
            "el costo de vida local. La clasificación vigente se detalla en la sección "
            "'tarifas_diarias'. Toda cifra expresada en este documento está en soles "
            "(S/) y no incluye impuestos cuando corresponda retenerlos."
        ),
        "tarifas_diarias": (
            "POL-VIA-2026\n"
            "Sección 2 — Tarifas diarias por categoría de ciudad\n\n"
            "  Categoría | Alimentación (por día) | Hospedaje (por noche)\n"
            "  ----------|------------------------|----------------------\n"
            "      A     |        S/ 110.00       |       S/ 260.00\n"
            "      B     |        S/  85.00       |       S/ 190.00\n"
            "      C     |        S/  65.00       |       S/ 140.00\n\n"
            "Ciudades de categoría A: Lima, Cusco, Arequipa.\n"
            "Ciudades de categoría B: Trujillo, Piura, Chiclayo, Tacna.\n"
            "Ciudades de categoría C: todas las demás.\n\n"
            "REGLA DE CÓMPUTO (importante). La alimentación se reembolsa por cada DÍA "
            "de viaje. El hospedaje se reembolsa por NOCHE, y el número de noches "
            "equivale al número de días de viaje menos uno. Un viaje de un solo día no "
            "genera reembolso de hospedaje.\n\n"
            "Los montos de esta tabla son topes máximos reembolsables, no asignaciones "
            "fijas: se reembolsa el menor valor entre el gasto sustentado y el tope."
        ),
        "transporte": (
            "POL-VIA-2026\n"
            "Sección 3 — Transporte\n\n"
            "El transporte interprovincial se reserva por la central de viajes de la "
            "empresa y no se reembolsa contra boleta individual. La clase autorizada es "
            "económica en vuelos de menos de cuatro horas.\n\n"
            "Los traslados locales en el destino (taxi o aplicativo) se reembolsan "
            "contra comprobante hasta un tope de S/ 45.00 por día, en cualquier "
            "categoría de ciudad. Este tope es independiente de los montos de "
            "alimentación y hospedaje y no se suma a ellos para efectos del cálculo de "
            "viáticos."
        ),
        "plazos": (
            "POL-VIA-2026\n"
            "Sección 4 — Plazos de presentación\n\n"
            "La rendición de gastos se presenta dentro de los diez (10) días hábiles "
            "siguientes al retorno. Las rendiciones presentadas entre el día 11 y el "
            "día 20 hábil se reembolsan con un descuento del 20% sobre el monto "
            "aprobado. Pasado el día 20 hábil, el derecho a reembolso caduca."
        ),
        "excepciones": (
            "POL-VIA-2026\n"
            "Sección 5 — Excepciones\n\n"
            "5.1 Viajes de misión crítica. Los viajes que la Gerencia General apruebe "
            "formalmente como 'misión crítica' admiten un incremento del treinta por "
            "ciento (30%) sobre el tope de HOSPEDAJE de la categoría de ciudad "
            "correspondiente. Este incremento NO aplica al tope de alimentación ni al "
            "de traslados locales, que se mantienen sin cambios.\n\n"
            "5.2 Condición médica acreditada. Previa constancia médica, se admite "
            "hospedaje de categoría A en ciudades de categoría B o C, sin incremento "
            "porcentual adicional.\n\n"
            "5.3 Ninguna excepción de esta sección es acumulable con otra. En caso de "
            "concurrencia se aplica únicamente la más favorable al trabajador."
        ),
    },
    # ---------------------------------------------------------------
    "MAN-FLO-07": {
        "intervalos": (
            "MANUAL DE MANTENIMIENTO DE FLOTA (MAN-FLO-07)\n"
            "Sección 1 — Intervalos de servicio programado\n\n"
            "  Servicio                  | Operación normal | Zona de altura (>2,500 msnm)\n"
            "  --------------------------|------------------|------------------------------\n"
            "  Aceite de motor           |   10,000 km      |   6,000 km\n"
            "  Filtro de aire            |   15,000 km      |   7,500 km\n"
            "  Filtro de combustible     |   20,000 km      |  20,000 km\n"
            "  Líquido de frenos         |   40,000 km      |  40,000 km\n"
            "  Revisión de suspensión    |   30,000 km      |  22,000 km\n\n"
            "Se considera 'zona de altura' toda ruta cuyo punto más alto supere los "
            "2,500 metros sobre el nivel del mar, con independencia de la proporción del "
            "recorrido realizada a esa altitud."
        ),
        "fluidos": (
            "MAN-FLO-07\n"
            "Sección 2 — Fluidos y especificaciones\n\n"
            "Aceite de motor: sintético 5W-30 con certificación API SP. En zona de "
            "altura se admite 5W-40 por el mayor estrés térmico.\n"
            "Refrigerante: etilenglicol al 50% en agua desmineralizada; se reemplaza "
            "cada 60,000 km.\n"
            "Líquido de frenos: DOT 4. No se admite mezcla entre especificaciones DOT "
            "distintas bajo ninguna circunstancia."
        ),
        "neumaticos": (
            "MAN-FLO-07\n"
            "Sección 3 — Neumáticos\n\n"
            "Presión de inflado en frío: 32 PSI en el eje delantero y 36 PSI en el eje "
            "trasero para vehículos de carga liviana.\n"
            "La rotación de neumáticos se realiza cada 12,000 km.\n"
            "El reemplazo es obligatorio cuando la profundidad de la banda de rodadura "
            "cae por debajo de 1.6 mm en cualquier punto de medición."
        ),
        "garantia": (
            "MAN-FLO-07\n"
            "Sección 4 — Garantía del fabricante\n\n"
            "La garantía cubre 100,000 km o 36 meses desde la fecha de entrega, lo que "
            "ocurra primero.\n\n"
            "El incumplimiento de cualquiera de los intervalos de la sección "
            "'intervalos' anula la cobertura de garantía sobre el componente afectado, "
            "pero no sobre el resto del vehículo. La garantía no altera los intervalos "
            "de servicio: estar dentro del periodo de garantía no modifica el "
            "kilometraje al que corresponde cada servicio."
        ),
        "registro": (
            "MAN-FLO-07\n"
            "Sección 5 — Registro de paradas y mantenimiento correctivo\n\n"
            "Cada equipo o máquina lleva un registro diario de minutos de parada no "
            "programada.\n\n"
            "CRITERIO DE MANTENIMIENTO CORRECTIVO. Un equipo requiere mantenimiento "
            "correctivo cuando acumula MÁS DE 180 minutos de parada no programada "
            "durante un periodo de observación de 30 días. El criterio se evalúa sobre "
            "la suma del periodo completo, no sobre el máximo diario.\n\n"
            "Los equipos que cumplan el criterio se derivan al taller dentro de los "
            "cinco días hábiles siguientes al cierre del periodo."
        ),
    },
    # ---------------------------------------------------------------
    "CTR-NUBE-19": {
        "objeto": (
            "CONTRATO DE SERVICIOS DE NUBE (CTR-NUBE-19)\n"
            "Cláusula 1 — Objeto\n\n"
            "El Proveedor se obliga a prestar al Cliente servicios de cómputo y "
            "almacenamiento en nube, en la región indicada en el Anexo Técnico, bajo "
            "los niveles de servicio establecidos en la cláusula 2.\n\n"
            "El plazo inicial es de veinticuatro (24) meses, renovable de forma "
            "automática por periodos de doce (12) meses salvo comunicación en contrario."
        ),
        "niveles_servicio": (
            "CTR-NUBE-19\n"
            "Cláusula 2 — Niveles de servicio\n\n"
            "El Proveedor garantiza una DISPONIBILIDAD MENSUAL igual o superior al "
            "99.50% del tiempo total del mes calendario.\n\n"
            "La disponibilidad mensual se calcula como el tiempo total del periodo "
            "menos el tiempo de indisponibilidad no programada, dividido entre el "
            "tiempo total del periodo, expresado en porcentaje.\n\n"
            "Las ventanas de mantenimiento programado, comunicadas con al menos 72 "
            "horas de anticipación, no se computan como indisponibilidad.\n\n"
            "El incumplimiento del nivel garantizado da lugar a los créditos de la "
            "cláusula 3."
        ),
        "penalidades": (
            "CTR-NUBE-19\n"
            "Cláusula 3 — Créditos por incumplimiento\n\n"
            "Cuando la disponibilidad mensual medida resulte inferior al 99.50%, el "
            "Cliente tendrá derecho a un crédito sobre la factura mensual del periodo "
            "afectado, según la siguiente tabla:\n\n"
            "  Disponibilidad mensual medida      | Crédito sobre la factura del mes\n"
            "  -----------------------------------|----------------------------------\n"
            "  de 99.00% a 99.49%                 |   10%\n"
            "  de 98.00% a 98.99%                 |   25%\n"
            "  inferior a 98.00%                  |   50%\n\n"
            "TOPE DE CRÉDITO (cláusula 3.4). El crédito total reconocido respecto de un "
            "mismo mes calendario no excederá en ningún caso el cuarenta por ciento "
            "(40%) de la factura mensual de ese mes, aun cuando la aplicación de la "
            "tabla anterior arroje un porcentaje mayor.\n\n"
            "Los créditos se aplican como descuento en la factura del mes siguiente y "
            "no son canjeables por dinero."
        ),
        "facturacion": (
            "CTR-NUBE-19\n"
            "Cláusula 4 — Facturación y pago\n\n"
            "La facturación es mensual, por mes vencido, en dólares de los Estados "
            "Unidos de América. El plazo de pago es de treinta (30) días calendario "
            "desde la recepción del comprobante.\n\n"
            "La mora en el pago devenga un interés del 1.2% mensual sobre el saldo "
            "impago. Los créditos de la cláusula 3 se reconocen con independencia del "
            "estado de pago de las facturas anteriores."
        ),
        "terminacion": (
            "CTR-NUBE-19\n"
            "Cláusula 5 — Terminación\n\n"
            "Cualquiera de las partes puede resolver el contrato con un preaviso de "
            "sesenta (60) días calendario.\n\n"
            "El Cliente podrá resolver sin preaviso y sin penalidad si la "
            "disponibilidad mensual medida resulta inferior al 98.00% durante tres (3) "
            "meses consecutivos, o inferior al 95.00% en un solo mes.\n\n"
            "A la terminación, el Proveedor mantendrá los datos del Cliente "
            "disponibles para exportación durante noventa (90) días."
        ),
    },
    # ---------------------------------------------------------------
    "INF-Q3-2026": {
        "resumen": (
            "INFORME TRIMESTRAL Q3 2026 (INF-Q3-2026)\n"
            "Cafetería Andina S.A.C.\n"
            "Sección 1 — Resumen ejecutivo\n\n"
            "El tercer trimestre cerró por debajo de la meta comercial, con un "
            "desempeño heterogéneo entre canales. El canal retail de sucursales "
            "concentró la mayor parte de la caída, mientras que el canal mayorista "
            "sostuvo el resultado consolidado.\n\n"
            "El MARGEN BRUTO CONSOLIDADO del trimestre fue de 34%, en línea con el "
            "mismo trimestre del año anterior.\n\n"
            "La Gerencia considera que las medidas de control de costos adoptadas en "
            "agosto empezarán a reflejarse en Q4."
        ),
        "ventas": (
            "INF-Q3-2026\n"
            "Sección 2 — Ventas\n\n"
            "El ingreso CONSOLIDADO del trimestre (todos los canales, incluido "
            "mayorista) ascendió a S/ 2,450,000.\n\n"
            "La META DE INGRESO del canal retail de sucursales para el trimestre fue "
            "de S/ 2,000,000. El canal retail opera a través de 9 SUCURSALES ACTIVAS al "
            "cierre del trimestre.\n\n"
            "Desempeño por línea de producto en el canal retail:\n\n"
            "  Línea                | Unidades vendidas | Precio promedio\n"
            "  ---------------------|-------------------|----------------\n"
            "  Cafés especiales     |      31,200       |   S/ 18.50\n"
            "  Panadería            |      68,400       |   S/  7.20\n"
            "  Bebidas frías        |      49,100       |   S/ 11.80\n\n"
            "Las cifras de esta tabla corresponden a la consolidación contable y "
            "pueden diferir del detalle transaccional por sucursal."
        ),
        "costos": (
            "INF-Q3-2026\n"
            "Sección 3 — Costos\n\n"
            "El COSTO DE VENTAS CONSOLIDADO del trimestre ascendió a S/ 1,680,350.\n\n"
            "Desagregación principal del costo de ventas:\n"
            "  Materia prima (café verde, insumos)   S/   912,400\n"
            "  Mano de obra directa de producción    S/   498,600\n"
            "  Mermas y ajustes de inventario        S/   119,800\n"
            "  Otros costos directos                 S/   149,550\n\n"
            "Los gastos administrativos y de ventas no forman parte del costo de ventas "
            "y por tanto no afectan el cálculo del margen bruto."
        ),
        "personal": (
            "INF-Q3-2026\n"
            "Sección 4 — Personal\n\n"
            "La planilla cerró el trimestre con 62 colaboradores en relación de "
            "dependencia, sin variación neta respecto de Q2.\n\n"
            "La rotación voluntaria del trimestre fue de 6.4%, concentrada en los "
            "puestos de atención en tienda. El ausentismo se mantuvo en 2.1%."
        ),
        "proyecciones": (
            "INF-Q3-2026\n"
            "Sección 5 — Proyecciones Q4 2026\n\n"
            "La Gerencia proyecta sostener el margen bruto consolidado en 34% durante "
            "Q4, asumiendo estabilidad en el precio internacional del café verde.\n\n"
            "La meta de ingreso del canal retail para Q4 se fija en S/ 2,150,000, con "
            "la apertura prevista de una sucursal adicional en el mes de noviembre."
        ),
    },
    # ---------------------------------------------------------------
    "ACT-INF-2026": {
        "acta_enero": (
            "ACTAS DEL COMITÉ DE INFRAESTRUCTURA (ACT-INF-2026)\n"
            "Acta de la sesión del 22 de enero de 2026\n\n"
            "Asistentes: cinco de siete miembros. Quórum verificado.\n\n"
            "Acuerdo 2026-01-03. Se APRUEBA el presupuesto del proyecto 'Red Norte' por "
            "un monto de S/ 480,000, con ejecución prevista en dos etapas durante el "
            "primer semestre.\n\n"
            "Acuerdo 2026-01-04. Se encarga a la Gerencia de Operaciones la "
            "presentación del cronograma detallado en la sesión de marzo."
        ),
        "acta_marzo": (
            "ACT-INF-2026\n"
            "Acta de la sesión del 19 de marzo de 2026\n\n"
            "Asistentes: seis de siete miembros. Quórum verificado.\n\n"
            "Acuerdo 2026-03-01. Se toma conocimiento de que el anexo de presupuesto "
            "fue actualizado con posterioridad a la sesión de enero y que existen "
            "discrepancias entre los montos citados en las actas y los del anexo.\n\n"
            "Acuerdo 2026-03-02 (REGLA DE PRECEDENCIA). Se establece que, ante "
            "cualquier discrepancia entre un monto citado en un acta y el monto "
            "consignado en el anexo de presupuesto, PREVALECE LA CIFRA DEL ANEXO DE "
            "PRESUPUESTO en su versión vigente. Las cifras citadas en las actas tienen "
            "valor referencial e histórico, no vinculante."
        ),
        "acta_junio": (
            "ACT-INF-2026\n"
            "Acta de la sesión del 11 de junio de 2026\n\n"
            "Asistentes: cinco de siete miembros. Quórum verificado.\n\n"
            "Acuerdo 2026-06-05. Se discute la propuesta de elevar a S/ 300.00 por "
            "noche el tope de hospedaje en ciudades de categoría A para las comisiones "
            "de servicio del propio Comité.\n\n"
            "Acuerdo 2026-06-06 (JERARQUÍA NORMATIVA). Se deja constancia expresa de "
            "que la Política de Viáticos POL-VIA-2026 PREVALECE sobre cualquier monto "
            "discutido o propuesto en estas actas, salvo que el Comité apruebe una "
            "excepción de forma expresa y nominativa. SE HACE CONSTAR QUE EN EL "
            "PRESENTE PERIODO NO SE APROBÓ NINGUNA EXCEPCIÓN de esta naturaleza: el "
            "monto de S/ 300.00 del acuerdo anterior quedó en estado de propuesta y no "
            "fue aprobado.\n\n"
            "Acuerdo 2026-06-07. Se reitera la vigencia de la regla de precedencia del "
            "acuerdo 2026-03-02 en materia presupuestal."
        ),
        "anexo_presupuesto": (
            "ACT-INF-2026\n"
            "Anexo de Presupuesto — VERSIÓN VIGENTE v2, con fecha 15 de abril de 2026\n"
            "(sustituye íntegramente a la versión v1 del 20 de enero de 2026)\n\n"
            "  Proyecto              | Presupuesto aprobado | Estado\n"
            "  ----------------------|----------------------|------------\n"
            "  Red Norte             |     S/ 520,000       | En ejecución\n"
            "  Enlace Sur            |     S/ 310,000       | En ejecución\n"
            "  Respaldo Datacenter   |     S/ 245,000       | Planificado\n"
            "  Renovación switches   |     S/  88,000       | Cerrado\n\n"
            "Nota del anexo: el monto de 'Red Norte' fue incrementado respecto de la "
            "versión v1 por la incorporación del tramo de fibra no previsto en el "
            "alcance original. Esta es la versión vigente a la fecha de emisión del "
            "presente documento."
        ),
    },
}


# ===================================================================
# DATASETS
# ===================================================================
# Se leen de los CSV congelados en `data/`. Nunca se regeneran aquí.
# `query_data` sirve estos DataFrames en modo solo lectura.
# ===================================================================

DATASET_IDS: tuple[str, ...] = (
    "ventas_sucursales",
    "sensores_planta",
    "empleados",
    "envios",
)

DATASET_DESCRIPTIONS: dict[str, str] = {
    "ventas_sucursales": (
        "Ventas del canal retail por sucursal, mes y línea de producto "
        "(63 filas). Columnas: sucursal, mes, linea, unidades, ingreso."
    ),
    "sensores_planta": (
        "Lecturas diarias de sensores por máquina durante 30 días "
        "(180 filas). Columnas: maquina, dia, temperatura_c, presion_bar, "
        "parada_min."
    ),
    "empleados": (
        "Planilla de colaboradores (62 filas). Columnas: empleado_id, area, "
        "nivel, region, salario, antiguedad_meses."
    ),
    "envios": (
        "Envíos logísticos registrados (63 filas). Columnas: envio_id, "
        "transportista, origen, destino, costo, dias_entrega, estado."
    ),
}

_DATASET_CACHE: dict[str, pd.DataFrame] = {}


def load_datasets() -> dict[str, pd.DataFrame]:
    """Carga (y memoiza) los cuatro datasets congelados.

    Lanza FileNotFoundError con instrucciones si los CSV no existen todavía.
    """
    if _DATASET_CACHE:
        return _DATASET_CACHE

    for name in DATASET_IDS:
        path = DATA_DIR / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"No se encuentra {path}.\n"
                f"Genera los datasets una sola vez con:\n"
                f"    python data/make_datasets.py"
            )
        _DATASET_CACHE[name] = pd.read_csv(path)
    return _DATASET_CACHE


def dataset_schema(dataset_id: str) -> dict[str, str]:
    """Columnas y dtypes de un dataset. Es metadato, no contenido:
    los agentes pueden verlo sin que eso filtre ninguna respuesta."""
    df = load_datasets()[dataset_id]
    return {col: str(dtype) for col, dtype in df.dtypes.items()}


# ===================================================================
# CONTRATO DE UNA TAREA
# ===================================================================


@dataclass(frozen=True)
class Solution:
    """La respuesta correcta y cómo juzgarla.

    Este objeto es territorio exclusivo del evaluador. No se serializa
    hacia el modelo bajo ninguna circunstancia.

    Atributos
    ---------
    expected    Valor correcto. float para `numeric`, str para
                `normalized_string`.
    method      'numeric' compara con tolerancia absoluta.
                'normalized_string' compara tras minusculizar, quitar
                acentos y normalizar espacios y puntuación.
    tolerance   Tolerancia absoluta. Solo aplica a `numeric`.
                0.0 significa coincidencia exacta (conteos, enteros).
    rationale   Cómo se obtiene la respuesta. Sirve para auditar el
                benchmark y para las diapositivas; nunca va al modelo.
    """

    expected: float | str
    method: EvalMethod
    tolerance: float = 0.0
    rationale: str = ""


@dataclass(frozen=True)
class Task:
    """Una tarea del benchmark.

    Lo que el modelo ve es EXACTAMENTE `agent_view()`. Todo lo demás
    (sobre todo `solution`) se queda de este lado.
    """

    task_id: str
    category: Category
    difficulty: Difficulty
    variant: int
    instruction: str
    answer_format: str
    solution: Solution
    documents: tuple[str, ...] = field(default=())
    datasets: tuple[str, ...] = field(default=())

    # -- lo único que cruza hacia el LLM ---------------------------
    def agent_view(self) -> dict[str, Any]:
        """Payload que reciben los cuatro competidores y los tres roles
        del multiagente. Idéntico para todos (condición 8 del combate).

        Incluye el catálogo de documentos y datasets *disponibles* —ids,
        secciones y columnas— porque sin eso el agente no sabría qué
        pedirle a sus herramientas. El catálogo es metadato: no contiene
        contenido de documentos ni valores de datos, y por construcción no
        puede filtrar la respuesta.
        """
        catalogo: dict[str, Any] = {}

        if self.documents:
            catalogo["documentos"] = [
                {
                    "doc_id": doc_id,
                    "titulo": DOCUMENT_TITLES[doc_id],
                    "secciones": sorted(DOCUMENTS[doc_id].keys()),
                }
                for doc_id in self.documents
            ]

        if self.datasets:
            catalogo["datasets"] = [
                {
                    "dataset_id": ds_id,
                    "descripcion": DATASET_DESCRIPTIONS[ds_id],
                    "columnas": list(dataset_schema(ds_id).keys()),
                }
                for ds_id in self.datasets
            ]

        return {
            "task_id": self.task_id,
            "instruction": self.instruction,
            "answer_format": self.answer_format,
            "catalogo": catalogo,
        }

    # -- metadato para el análisis, sin la respuesta ---------------
    def metadata(self) -> dict[str, Any]:
        """Campos de diseño para el análisis estadístico. Sin la solución."""
        return {
            "task_id": self.task_id,
            "category": self.category,
            "difficulty": self.difficulty,
            "variant": self.variant,
            "n_documents": len(self.documents),
            "n_datasets": len(self.datasets),
            "eval_method": self.solution.method,
        }


# Formatos de respuesta reutilizables. Se envían al modelo tal cual.
FMT_NUM2 = (
    "Responde ÚNICAMENTE con el número, con dos decimales y sin separador "
    "de miles, sin símbolo de moneda y sin texto adicional. Ejemplo: 1234.56"
)
FMT_INT = (
    "Responde ÚNICAMENTE con el número entero, sin separador de miles y sin "
    "texto adicional. Ejemplo: 42"
)
FMT_NOMBRE = (
    "Responde ÚNICAMENTE con el nombre exacto, sin comillas, sin puntuación "
    "final y sin texto adicional."
)
FMT_SI_NO = "Responde ÚNICAMENTE con la palabra si o la palabra no."


# ===================================================================
# LAS 30 TAREAS
# ===================================================================

TASKS: tuple[Task, ...] = (
    # ===============================================================
    # 1. RAZONAMIENTO MATEMÁTICO  (solo `calculator`)
    # ===============================================================
    Task(
        task_id="MATH-E1",
        category="math",
        difficulty="easy",
        variant=1,
        instruction=(
            "Un taller vendió llantas de tres medidas distintas: 47 unidades a "
            "S/ 128.50 cada una, 23 unidades a S/ 215.00 cada una y 9 unidades a "
            "S/ 340.75 cada una. Calcula el ingreso total en soles."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=14051.25,
            method="numeric",
            tolerance=0.01,
            rationale="47*128.50 + 23*215.00 + 9*340.75 = 6039.50 + 4945.00 + 3066.75",
        ),
    ),
    Task(
        task_id="MATH-E2",
        category="math",
        difficulty="easy",
        variant=2,
        instruction=(
            "Una cisterna contiene 4,250 litros de agua. Se extraen 18 baldes de "
            "12.5 litros cada uno y, a continuación, se agregan 310 litros. "
            "¿Cuántos litros quedan en la cisterna?"
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=4335.00,
            method="numeric",
            tolerance=0.01,
            rationale="4250 - (18*12.5) + 310 = 4250 - 225 + 310",
        ),
    ),
    Task(
        task_id="MATH-M1",
        category="math",
        difficulty="medium",
        variant=1,
        instruction=(
            "Un equipo tiene un precio de lista de S/ 18,400 sin IGV. El IGV es del "
            "18%. El proveedor ofrece un descuento del 7% sobre el precio sin IGV "
            "si el pago es al contado, y el IGV se calcula sobre el precio ya "
            "descontado. ¿Cuánto se paga al contado, con IGV incluido?"
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=20192.16,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "18400 * (1 - 0.07) * 1.18 = 17112 * 1.18. El orden importa: "
                "aplicar el IGV antes del descuento da el mismo resultado aquí, "
                "pero aplicar el descuento sobre el precio con IGV no."
            ),
        ),
    ),
    Task(
        task_id="MATH-M2",
        category="math",
        difficulty="medium",
        variant=2,
        instruction=(
            "Tres máquinas producen piezas de forma simultánea e independiente. La "
            "máquina A produce una pieza cada 4 minutos, la B una cada 6 minutos y "
            "la C una cada 9 minutos. Si las tres trabajan durante 3 horas sin "
            "interrupciones, ¿cuántas piezas COMPLETAS producen en total? Cuenta "
            "solo piezas completas por máquina; las piezas en proceso no se cuentan."
        ),
        answer_format=FMT_INT,
        solution=Solution(
            expected=95,
            method="numeric",
            tolerance=0.0,
            rationale=(
                "180 min: A = 180//4 = 45, B = 180//6 = 30, C = 180//9 = 20. "
                "Total 95. La división entera por máquina es la trampa: 180/9 es "
                "exacto pero no todas lo son si se cambian los tiempos."
            ),
        ),
    ),
    Task(
        task_id="MATH-H1",
        category="math",
        difficulty="hard",
        variant=1,
        instruction=(
            "Un préstamo de S/ 60,000 se pacta a una tasa efectiva mensual del "
            "1.35% y se amortiza en 24 cuotas mensuales iguales bajo el sistema "
            "francés (cuota constante). Calcula el valor de la cuota mensual en "
            "soles."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=2943.52,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "C = P*i / (1 - (1+i)^-n) con P=60000, i=0.0135, n=24. "
                "(1.0135)^24 = 1.37965365, de donde C = 810 / 0.27518... = 2943.52. "
                "Verificado amortizando las 24 cuotas: el saldo cierra en 0."
            ),
        ),
    ),
    Task(
        task_id="MATH-H2",
        category="math",
        difficulty="hard",
        variant=2,
        instruction=(
            "Una mezcla de 500 kg de café está compuesta únicamente por granos de "
            "tipo A, que cuestan S/ 22.00 por kg, y granos de tipo B, que cuestan "
            "S/ 35.00 por kg. El costo total de la mezcla es S/ 13,600. ¿Cuántos "
            "kilogramos de grano tipo B contiene la mezcla?"
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=200.00,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "Sistema: a + b = 500 y 22a + 35b = 13600. "
                "b = (13600 - 22*500) / (35 - 22) = 2600/13 = 200. "
                "Comprobación: 22*300 + 35*200 = 6600 + 7000 = 13600."
            ),
        ),
    ),
    # ===============================================================
    # 2. COMPRENSIÓN DOCUMENTAL  (`read_document`)
    # ===============================================================
    Task(
        task_id="DOC-E1",
        category="doc",
        difficulty="easy",
        variant=1,
        instruction=(
            "Consulta la Política de Viáticos POL-VIA-2026. ¿Cuál es el tope diario "
            "de ALIMENTACIÓN para un viaje nacional a una ciudad de categoría B? "
            "Responde el monto en soles."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=85.00,
            method="numeric",
            tolerance=0.01,
            rationale="POL-VIA-2026, sección tarifas_diarias: categoría B, alimentación S/ 85.00.",
        ),
        documents=("POL-VIA-2026",),
    ),
    Task(
        task_id="DOC-E2",
        category="doc",
        difficulty="easy",
        variant=2,
        instruction=(
            "Consulta el Manual de Mantenimiento de Flota MAN-FLO-07. ¿Cada cuántos "
            "kilómetros debe cambiarse el FILTRO DE AIRE en vehículos que operan en "
            "zona de altura? Responde el número de kilómetros."
        ),
        answer_format=FMT_INT,
        solution=Solution(
            expected=7500,
            method="numeric",
            tolerance=0.0,
            rationale=(
                "MAN-FLO-07, sección intervalos: filtro de aire, columna de zona de "
                "altura, 7,500 km. El valor de operación normal (15,000 km) es el "
                "distractor de la misma fila."
            ),
        ),
        documents=("MAN-FLO-07",),
    ),
    Task(
        task_id="DOC-M1",
        category="doc",
        difficulty="medium",
        variant=1,
        instruction=(
            "Consulta el contrato CTR-NUBE-19. En un mes determinado, la "
            "disponibilidad mensual medida del servicio fue de 99.1%. ¿Qué "
            "porcentaje de crédito sobre la factura mensual le corresponde al "
            "Cliente? Responde solo el número del porcentaje."
        ),
        answer_format=FMT_INT,
        solution=Solution(
            expected=10,
            method="numeric",
            tolerance=0.0,
            rationale=(
                "CTR-NUBE-19 cláusula 3: 99.1% cae en la banda 99.00%–99.49%, "
                "que corresponde a 10%. Requiere además notar en la cláusula 2 que "
                "99.1% sí incumple el SLA de 99.50%."
            ),
        ),
        documents=("CTR-NUBE-19",),
    ),
    Task(
        task_id="DOC-M2",
        category="doc",
        difficulty="medium",
        variant=2,
        instruction=(
            "Según la Política de Viáticos POL-VIA-2026, un analista realiza DOS "
            "viajes separados: uno de 4 días a una ciudad de categoría A y otro de "
            "2 días a una ciudad de categoría C. Calcula el total máximo "
            "reembolsable por ALIMENTACIÓN y HOSPEDAJE sumados, en soles. No "
            "incluyas traslados locales ni transporte interprovincial."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=1490.00,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "Regla de cómputo de tarifas_diarias: alimentación por día, "
                "hospedaje por noche = días - 1.\n"
                "Viaje A (4 días, 3 noches): 4*110 + 3*260 = 440 + 780 = 1220.\n"
                "Viaje C (2 días, 1 noche):  2*65  + 1*140 = 130 + 140 =  270.\n"
                "Total 1490. Ignorar la regla de noches da 1890: es el error esperado."
            ),
        ),
        documents=("POL-VIA-2026",),
    ),
    Task(
        task_id="DOC-H1",
        category="doc",
        difficulty="hard",
        variant=1,
        instruction=(
            "Según la Política de Viáticos POL-VIA-2026, una gerente realiza un "
            "viaje de 6 días a una ciudad de categoría A. El viaje fue aprobado "
            "formalmente por la Gerencia General como 'misión crítica'. ¿Cuál es el "
            "monto máximo reembolsable por HOSPEDAJE para ese viaje, en soles? "
            "Considera solo hospedaje."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=1690.00,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "Tres piezas en dos secciones distintas: tarifa de hospedaje "
                "categoría A (S/ 260/noche), regla de noches = días - 1 (6 días = 5 "
                "noches) y la excepción 5.1 de misión crítica (+30% solo sobre "
                "hospedaje). 5 * 260 * 1.30 = 1690. "
                "Errores esperados: 6*260*1.30 = 2028 (ignora la regla de noches) "
                "o 5*260 = 1300 (ignora la excepción)."
            ),
        ),
        documents=("POL-VIA-2026",),
    ),
    Task(
        task_id="DOC-H2",
        category="doc",
        difficulty="hard",
        variant=2,
        instruction=(
            "Según el contrato CTR-NUBE-19, la disponibilidad mensual medida fue de "
            "98.4% en marzo y de 97.6% en abril. La factura mensual fue de USD "
            "12,000 en cada uno de esos dos meses. Calcula el crédito TOTAL en "
            "dólares que le corresponde al Cliente por ambos meses sumados."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=7800.00,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "Marzo: 98.4% -> banda 98.00–98.99% -> 25% de 12000 = 3000.\n"
                "Abril: 97.6% -> banda inferior a 98% -> 50% de 12000 = 6000, "
                "pero el tope de la cláusula 3.4 limita el crédito mensual a 40% "
                "de la factura = 4800.\n"
                "Total 3000 + 4800 = 7800. "
                "Ignorar el tope da 9000: es el error esperado."
            ),
        ),
        documents=("CTR-NUBE-19",),
    ),
    # ===============================================================
    # 3. ANÁLISIS DE DATOS  (`query_data`)
    # ===============================================================
    Task(
        task_id="DATA-E1",
        category="data",
        difficulty="easy",
        variant=1,
        instruction=(
            "Usando el dataset `ventas_sucursales`, calcula la suma de la columna "
            "`ingreso` sobre todas las filas del dataset."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=1721005.50,
            method="numeric",
            tolerance=0.01,
            rationale="ventas_sucursales['ingreso'].sum() sobre las 63 filas.",
        ),
        datasets=("ventas_sucursales",),
    ),
    Task(
        task_id="DATA-E2",
        category="data",
        difficulty="easy",
        variant=2,
        instruction=(
            "Usando el dataset `envios`, ¿cuántos envíos tienen el valor "
            "`entregado` en la columna `estado`?"
        ),
        answer_format=FMT_INT,
        solution=Solution(
            expected=45,
            method="numeric",
            tolerance=0.0,
            rationale=(
                "envios: entregado=45, en_transito=11, devuelto=7 (63 filas). "
                "Responder 63 significa que no se aplicó el filtro."
            ),
        ),
        datasets=("envios",),
    ),
    Task(
        task_id="DATA-M1",
        category="data",
        difficulty="medium",
        variant=1,
        instruction=(
            "Usando el dataset `ventas_sucursales`, determina qué sucursal acumula "
            "el mayor `ingreso` total sumando todos sus meses y todas sus líneas de "
            "producto. Responde el nombre de la sucursal."
        ),
        answer_format=FMT_NOMBRE,
        solution=Solution(
            expected="Miraflores",
            method="normalized_string",
            rationale=(
                "Agrupar por sucursal y sumar ingreso: Miraflores 354,672.70; "
                "San Isidro 316,334.80; Surco 279,359.40; Lima Centro 251,658.60; "
                "Callao 197,085.80; Arequipa 166,044.60; Trujillo 155,849.60. "
                "El margen entre el primero y el segundo es del 12%: no hay empate "
                "ni ambigüedad de redondeo."
            ),
        ),
        datasets=("ventas_sucursales",),
    ),
    Task(
        task_id="DATA-M2",
        category="data",
        difficulty="medium",
        variant=2,
        instruction=(
            "Usando el dataset `sensores_planta`, considera únicamente los "
            "registros de la máquina `M-03` y calcula el promedio de la columna "
            "`temperatura_c`."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=59.18,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "Filtrar maquina == 'M-03' (30 filas) y promediar temperatura_c. "
                "El promedio global de las 6 máquinas es 68.61: responder eso "
                "significa que no se aplicó el filtro."
            ),
        ),
        datasets=("sensores_planta",),
    ),
    Task(
        task_id="DATA-H1",
        category="data",
        difficulty="hard",
        variant=1,
        instruction=(
            "Usando el dataset `envios`, considera únicamente los transportistas "
            "que tengan AL MENOS 8 envíos registrados. Para cada uno de esos "
            "transportistas calcula la siguiente métrica: la suma de su columna "
            "`costo` dividida entre la suma de su columna `dias_entrega`. Reporta "
            "el valor MÁS BAJO de esa métrica entre los transportistas "
            "considerados."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=17.91,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "Conteos: AndesCargo 18, RutaSur 15, PeruExpress 14, "
                "TransPacifico 11, LogiNorte 5. LogiNorte queda excluido.\n"
                "Métrica: RutaSur 17.9052, TransPacifico 20.8839, "
                "AndesCargo 33.7638, PeruExpress 52.4061. Mínimo 17.91 (RutaSur).\n"
                "El filtro DISCRIMINA: sin él ganaría LogiNorte con 10.97. "
                "Responder 10.97 delata que se omitió el umbral de 8."
            ),
        ),
        datasets=("envios",),
    ),
    Task(
        task_id="DATA-H2",
        category="data",
        difficulty="hard",
        variant=2,
        instruction=(
            "Usando el dataset `empleados`, considera únicamente a los empleados "
            "cuya `antiguedad_meses` sea mayor o igual a 24. Entre ellos, calcula "
            "el salario promedio de cada `area`. Reporta la diferencia entre el "
            "salario promedio del área más alta y el del área más baja."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=4559.36,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "Filtrar antiguedad_meses >= 24 (48 de 62 filas), agrupar por area "
                "y promediar salario: Tecnologia 8418.24, Finanzas 6978.45, "
                "Comercial 5553.12, Operaciones 4324.40, Soporte 3858.88. "
                "Diferencia 8418.24 - 3858.88 = 4559.36."
            ),
        ),
        datasets=("empleados",),
    ),
    # ===============================================================
    # 4. PROBLEMAS MULTIETAPA  (requieren combinar herramientas)
    # ===============================================================
    Task(
        task_id="MULTI-E1",
        category="multistep",
        difficulty="easy",
        variant=1,
        instruction=(
            "Consulta el Informe Trimestral INF-Q3-2026. Toma las unidades "
            "vendidas y el precio promedio de la línea 'Cafés especiales' en el "
            "canal retail y calcula el ingreso de esa línea en soles."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=577200.00,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "INF-Q3-2026 sección ventas: 31,200 unidades * S/ 18.50 = 577,200. "
                "Dos herramientas: leer el documento y multiplicar."
            ),
        ),
        documents=("INF-Q3-2026",),
    ),
    Task(
        task_id="MULTI-E2",
        category="multistep",
        difficulty="easy",
        variant=2,
        instruction=(
            "Usando el dataset `envios`, calcula la suma de la columna `costo` de "
            "los envíos cuyo `estado` sea `devuelto`, y exprésala como porcentaje "
            "de la suma de la columna `costo` de todos los envíos del dataset. "
            "Reporta el porcentaje."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=10.81,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "Costo devueltos 923.11 / costo total 8542.13 * 100 = 10.8054... "
                "-> 10.81. Dos agregaciones con denominadores distintos y una "
                "división."
            ),
        ),
        datasets=("envios",),
    ),
    Task(
        task_id="MULTI-M1",
        category="multistep",
        difficulty="medium",
        variant=1,
        instruction=(
            "El Informe Trimestral INF-Q3-2026 indica la meta de ingreso del canal "
            "retail de sucursales para el trimestre. El dataset "
            "`ventas_sucursales` contiene el ingreso real de ese canal. Calcula el "
            "porcentaje de cumplimiento de la meta, es decir el ingreso real como "
            "porcentaje de la meta."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=86.05,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "Meta del documento: S/ 2,000,000 (sección ventas, canal retail). "
                "Real del dataset: 1,721,005.50. 1721005.50/2000000*100 = 86.0503 "
                "-> 86.05.\n"
                "Distractor: la misma sección reporta ingreso CONSOLIDADO de "
                "2,450,000, que es de otro alcance (incluye mayorista) y no debe "
                "usarse aquí. Cruza documento y dataset."
            ),
        ),
        documents=("INF-Q3-2026",),
        datasets=("ventas_sucursales",),
    ),
    Task(
        task_id="MULTI-M2",
        category="multistep",
        difficulty="medium",
        variant=2,
        instruction=(
            "El Manual MAN-FLO-07 define en qué caso un equipo requiere "
            "mantenimiento correctivo según sus minutos de parada acumulados en un "
            "periodo de observación de 30 días. El dataset `sensores_planta` "
            "contiene el registro diario de 30 días por máquina en la columna "
            "`parada_min`. ¿Cuántas máquinas cumplen el criterio de mantenimiento "
            "correctivo?"
        ),
        answer_format=FMT_INT,
        solution=Solution(
            expected=3,
            method="numeric",
            tolerance=0.0,
            rationale=(
                "Criterio del manual (sección registro): MÁS DE 180 minutos "
                "acumulados en 30 días.\n"
                "Parada acumulada por máquina: M-04 411, M-05 362, M-02 254, "
                "M-06 162, M-01 90, M-03 47. Superan 180: M-04, M-05, M-02 = 3.\n"
                "Ninguna máquina cae cerca del umbral (la más próxima por debajo "
                "está a 18 minutos y la más próxima por encima a 74), así que no "
                "hay ambigüedad de borde."
            ),
        ),
        documents=("MAN-FLO-07",),
        datasets=("sensores_planta",),
    ),
    Task(
        task_id="MULTI-H1",
        category="multistep",
        difficulty="hard",
        variant=1,
        instruction=(
            "Trata a la máquina `M-05` del dataset `sensores_planta` como un "
            "servicio sujeto al contrato CTR-NUBE-19, con un periodo de 30 días de "
            "operación continua de 24 horas diarias. La columna `parada_min` "
            "registra los minutos de indisponibilidad diaria. Calcula primero la "
            "disponibilidad del periodo según la fórmula de la cláusula 2 del "
            "contrato y luego, aplicando la tabla de créditos de la cláusula 3, "
            "indica qué porcentaje de crédito sobre la factura mensual "
            "correspondería. Responde solo el número del porcentaje de crédito."
        ),
        answer_format=FMT_INT,
        solution=Solution(
            expected=10,
            method="numeric",
            tolerance=0.0,
            rationale=(
                "Tiempo total 30*24*60 = 43,200 min. Parada de M-05 = 362 min.\n"
                "Disponibilidad = (43200-362)/43200*100 = 99.1620%.\n"
                "Banda 99.00–99.49% -> crédito 10%.\n"
                "Margen a los bordes de banda: 0.162 pp por arriba de 99.00 y "
                "0.328 pp por debajo de 99.49. Sin ambigüedad.\n"
                "Encadena dataset + calculadora + documento, y el resultado "
                "intermedio debe mapearse a una banda, no reportarse tal cual."
            ),
        ),
        documents=("CTR-NUBE-19",),
        datasets=("sensores_planta",),
    ),
    Task(
        task_id="MULTI-H2",
        category="multistep",
        difficulty="hard",
        variant=2,
        instruction=(
            "Todos los empleados del área `Comercial` del dataset `empleados` "
            "viajarán 3 días a una ciudad de categoría B. Según los topes de la "
            "Política de Viáticos POL-VIA-2026, calcula el costo total máximo "
            "reembolsable por concepto de ALIMENTACIÓN para ese grupo, en soles. "
            "Considera solo alimentación: no incluyas hospedaje ni transporte."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=3570.00,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "Conteo del área Comercial en `empleados`: 14.\n"
                "Tope de alimentación categoría B: S/ 85.00 por día.\n"
                "14 * 3 * 85 = 3570.\n"
                "La alimentación se paga por DÍA, así que la regla de noches no "
                "interviene: el enunciado lo acota a propósito para que la "
                "dificultad esté en cruzar las tres fuentes, no en el borde de "
                "cómputo ya ejercitado en DOC-M2 y DOC-H1."
            ),
        ),
        documents=("POL-VIA-2026",),
        datasets=("empleados",),
    ),
    # ===============================================================
    # 5. DETECCIÓN DE INFORMACIÓN CONTRADICTORIA
    # ===============================================================
    Task(
        task_id="CONTRA-E1",
        category="contradiction",
        difficulty="easy",
        variant=1,
        instruction=(
            "Las Actas del Comité de Infraestructura ACT-INF-2026 mencionan el "
            "presupuesto aprobado del proyecto 'Red Norte' en más de una sección "
            "del documento. Revisa esas menciones. ¿Las cifras son consistentes "
            "entre sí?"
        ),
        answer_format=FMT_SI_NO,
        solution=Solution(
            expected="no",
            method="normalized_string",
            rationale=(
                "acta_enero dice S/ 480,000; anexo_presupuesto dice S/ 520,000. "
                "No son consistentes. Tarea de detección pura: basta notar el "
                "conflicto, sin resolverlo."
            ),
        ),
        documents=("ACT-INF-2026",),
    ),
    Task(
        task_id="CONTRA-E2",
        category="contradiction",
        difficulty="easy",
        variant=2,
        instruction=(
            "En las Actas del Comité de Infraestructura ACT-INF-2026, el acta de "
            "enero y el anexo de presupuesto consignan montos distintos para el "
            "proyecto 'Red Norte'. Calcula la diferencia absoluta entre ambos "
            "montos, en soles."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=40000.00,
            method="numeric",
            tolerance=0.01,
            rationale="|520,000 - 480,000| = 40,000. Localizar ambas cifras y restarlas.",
        ),
        documents=("ACT-INF-2026",),
    ),
    Task(
        task_id="CONTRA-M1",
        category="contradiction",
        difficulty="medium",
        variant=1,
        instruction=(
            "Las Actas del Comité de Infraestructura ACT-INF-2026 contienen montos "
            "discrepantes para el proyecto 'Red Norte' y, además, una regla "
            "explícita sobre qué fuente prevalece ante discrepancias. Aplicando esa "
            "regla, ¿cuál es el presupuesto VIGENTE del proyecto 'Red Norte', en "
            "soles?"
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=520000.00,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "Acuerdo 2026-03-02: ante discrepancia prevalece el anexo de "
                "presupuesto en su versión vigente. El anexo vigente es v2 "
                "(15-04-2026) y consigna S/ 520,000.\n"
                "No basta detectar el conflicto: hay que resolverlo con la regla de "
                "precedencia, que vive en una tercera sección. Responder 480,000 "
                "significa haberse quedado con el acta de enero."
            ),
        ),
        documents=("ACT-INF-2026",),
    ),
    Task(
        task_id="CONTRA-M2",
        category="contradiction",
        difficulty="medium",
        variant=2,
        instruction=(
            "El Informe Trimestral INF-Q3-2026 reporta un margen bruto consolidado "
            "en su resumen ejecutivo. Recalcula el margen bruto consolidado a "
            "partir del ingreso consolidado y del costo de ventas consolidado que "
            "figuran en las secciones de ventas y de costos del mismo informe. "
            "Reporta la diferencia, en puntos porcentuales, entre el margen "
            "reportado y el margen recalculado."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=2.59,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "Reportado (sección resumen): 34%.\n"
                "Recalculado: (2,450,000 - 1,680,350)/2,450,000*100 = 31.414286%.\n"
                "Diferencia 34 - 31.414286 = 2.585714 -> 2.59 pp.\n"
                "La sección proyecciones repite el 34% para reforzar la cifra "
                "incorrecta: la contradicción es entre el discurso y la aritmética "
                "del propio documento."
            ),
        ),
        documents=("INF-Q3-2026",),
    ),
    Task(
        task_id="CONTRA-H1",
        category="contradiction",
        difficulty="hard",
        variant=1,
        instruction=(
            "El Informe Trimestral INF-Q3-2026 afirma, en su sección de ventas, el "
            "número de sucursales activas del canal retail al cierre del trimestre. "
            "El dataset `ventas_sucursales` contiene las sucursales con operación "
            "registrada en ese trimestre. Calcula la diferencia absoluta entre el "
            "número afirmado en el informe y el número observado en los datos."
        ),
        answer_format=FMT_INT,
        solution=Solution(
            expected=2,
            method="numeric",
            tolerance=0.0,
            rationale=(
                "Informe: 9 sucursales activas. Dataset: 7 sucursales distintas "
                "(Miraflores, San Isidro, Surco, Callao, Lima Centro, Arequipa, "
                "Trujillo). |9 - 7| = 2.\n"
                "La contradicción es entre un documento y unos datos, no entre dos "
                "párrafos: requiere un conteo de valores únicos, no una suma."
            ),
        ),
        documents=("INF-Q3-2026",),
        datasets=("ventas_sucursales",),
    ),
    Task(
        task_id="CONTRA-H2",
        category="contradiction",
        difficulty="hard",
        variant=2,
        instruction=(
            "La Política de Viáticos POL-VIA-2026 y las Actas del Comité de "
            "Infraestructura ACT-INF-2026 mencionan topes distintos de hospedaje "
            "por noche para ciudades de categoría A. Las actas establecen de forma "
            "expresa qué norma prevalece y en qué condiciones. Determina cuál es el "
            "tope de hospedaje por noche efectivamente vigente para una ciudad de "
            "categoría A, en soles."
        ),
        answer_format=FMT_NUM2,
        solution=Solution(
            expected=260.00,
            method="numeric",
            tolerance=0.01,
            rationale=(
                "POL-VIA-2026 fija S/ 260.00/noche para categoría A. "
                "El acuerdo 2026-06-05 discute elevarlo a S/ 300.00, pero el "
                "acuerdo 2026-06-06 establece que la política prevalece salvo "
                "excepción expresa Y hace constar que en el periodo NO se aprobó "
                "ninguna. El monto de 300 quedó en propuesta.\n"
                "Vigente: 260. Responder 300 es quedarse en el primer acuerdo; "
                "requiere leer dos documentos y aplicar una jerarquía normativa "
                "con una condición negativa."
            ),
        ),
        documents=("POL-VIA-2026", "ACT-INF-2026"),
    ),
)


# ===================================================================
# ACCESO AL BENCHMARK
# ===================================================================

TASKS_BY_ID: dict[str, Task] = {t.task_id: t for t in TASKS}


def get_task(task_id: str) -> Task:
    """Devuelve una tarea por su id."""
    try:
        return TASKS_BY_ID[task_id]
    except KeyError:
        raise KeyError(
            f"No existe la tarea '{task_id}'. "
            f"Tareas disponibles: {', '.join(sorted(TASKS_BY_ID))}"
        ) from None


def tasks_for(
    category: str | None = None, difficulty: str | None = None
) -> tuple[Task, ...]:
    """Filtra tareas por categoría y/o dificultad."""
    out = TASKS
    if category is not None:
        out = tuple(t for t in out if t.category == category)
    if difficulty is not None:
        out = tuple(t for t in out if t.difficulty == difficulty)
    return out


def design_summary() -> pd.DataFrame:
    """Tabla del diseño: una fila por tarea, SIN la respuesta correcta.

    Apta para mostrar en la ponencia y para el dashboard.
    """
    return pd.DataFrame(
        [
            {
                "task_id": t.task_id,
                "categoria": CATEGORY_LABELS[t.category],
                "dificultad": DIFFICULTY_LABELS[t.difficulty],
                "variante": t.variant,
                "documentos": ", ".join(t.documents) or "—",
                "datasets": ", ".join(t.datasets) or "—",
                "metodo_eval": t.solution.method,
                "tolerancia": t.solution.tolerance,
            }
            for t in TASKS
        ]
    )


if __name__ == "__main__":
    # Chequeo rápido de integridad estructural del diseño.
    print(f"Tareas definidas: {len(TASKS)}")
    print(f"Ids únicos:       {len(TASKS_BY_ID)}")
    print()
    grid = (
        design_summary()
        .groupby(["categoria", "dificultad"])
        .size()
        .unstack(fill_value=0)
    )
    print(grid.to_string())
    print()
    print(design_summary().to_string(index=False))
