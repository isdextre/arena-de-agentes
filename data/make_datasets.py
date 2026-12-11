"""
data/make_datasets.py — generador de los datasets sintéticos del benchmark.

Se ejecuta UNA SOLA VEZ y congela los resultados como CSV en esta misma
carpeta. `benchmark.py` solo *lee* esos CSV; nunca los regenera.

¿Por qué congelarlos?
    Las respuestas correctas de las tareas de análisis de datos se derivan
    de estos números. Si los datos se regeneraran en cada corrida, un
    cambio de versión en el generador de aleatorios movería los valores y
    las respuestas correctas quedarían desincronizadas en silencio. Los CSV
    congelados y versionados en git eliminan ese riesgo por completo.

Uso:
    python data/make_datasets.py            # genera si no existen
    python data/make_datasets.py --force    # regenera (invalida respuestas)
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
SEED = 7312


# ===================================================================
# ventas_sucursales — 7 sucursales x 3 meses x 3 lineas = 63 filas
# ===================================================================
def build_ventas_sucursales() -> pd.DataFrame:
    rng = random.Random(SEED + 1)

    sucursales = [
        "Miraflores",
        "San Isidro",
        "Surco",
        "Callao",
        "Lima Centro",
        "Arequipa",
        "Trujillo",
    ]
    meses = ["2026-07", "2026-08", "2026-09"]
    lineas = ["Cafes especiales", "Panaderia", "Bebidas frias"]

    # Escala por sucursal: sucursales grandes y chicas, sin aleatoriedad.
    escala = {
        "Miraflores": 1.00,
        "San Isidro": 0.94,
        "Surco": 0.81,
        "Callao": 0.58,
        "Lima Centro": 0.72,
        "Arequipa": 0.49,
        "Trujillo": 0.43,
    }
    # Precio unitario promedio por linea (soles).
    precio = {"Cafes especiales": 18.50, "Panaderia": 7.20, "Bebidas frias": 11.80}
    # Volumen base de unidades por linea.
    base_unidades = {"Cafes especiales": 2400, "Panaderia": 4100, "Bebidas frias": 3000}

    filas = []
    for suc in sucursales:
        for i, mes in enumerate(meses):
            # Tendencia mensual suave, igual para todas las sucursales.
            tendencia = [1.00, 1.06, 1.11][i]
            for linea in lineas:
                jitter = rng.uniform(0.88, 1.12)
                unidades = int(round(base_unidades[linea] * escala[suc] * tendencia * jitter))
                ingreso = round(unidades * precio[linea], 2)
                filas.append(
                    {
                        "sucursal": suc,
                        "mes": mes,
                        "linea": linea,
                        "unidades": unidades,
                        "ingreso": ingreso,
                    }
                )
    return pd.DataFrame(filas)


# ===================================================================
# sensores_planta — 6 maquinas x 30 dias = 180 filas
# ===================================================================
def build_sensores_planta() -> pd.DataFrame:
    rng = random.Random(SEED + 2)

    maquinas = ["M-01", "M-02", "M-03", "M-04", "M-05", "M-06"]
    # Perfil por maquina: (temp_media, presion_media, parada_media_min)
    perfil = {
        "M-01": (62.0, 4.10, 3.0),
        "M-02": (71.5, 3.85, 9.5),
        "M-03": (58.4, 4.42, 1.5),
        "M-04": (79.2, 3.60, 14.0),
        "M-05": (66.8, 4.05, 11.5),
        "M-06": (74.3, 3.95, 5.5),
    }

    filas = []
    for maq in maquinas:
        t_mu, p_mu, par_mu = perfil[maq]
        for dia in range(1, 31):
            filas.append(
                {
                    "maquina": maq,
                    "dia": dia,
                    "temperatura_c": round(t_mu + rng.uniform(-4.5, 4.5), 1),
                    "presion_bar": round(p_mu + rng.uniform(-0.35, 0.35), 2),
                    "parada_min": max(0, int(round(par_mu + rng.uniform(-par_mu, par_mu)))),
                }
            )
    return pd.DataFrame(filas)


# ===================================================================
# empleados — 62 filas con conteos fijos por area
# ===================================================================
def build_empleados() -> pd.DataFrame:
    rng = random.Random(SEED + 3)

    # Conteos EXACTOS por area (no aleatorios): varias tareas dependen de ellos.
    conteos = {
        "Comercial": 14,
        "Operaciones": 16,
        "Tecnologia": 12,
        "Finanzas": 9,
        "Soporte": 11,
    }
    salario_base = {
        "Comercial": 5200,
        "Operaciones": 4300,
        "Tecnologia": 7900,
        "Finanzas": 6400,
        "Soporte": 3600,
    }
    niveles = ["Junior", "Semi senior", "Senior"]
    factor_nivel = {"Junior": 0.78, "Semi senior": 1.00, "Senior": 1.38}
    regiones = ["Lima", "Norte", "Sur", "Centro"]

    filas = []
    emp = 1
    for area, n in conteos.items():
        for k in range(n):
            nivel = niveles[k % 3]
            salario = round(
                salario_base[area] * factor_nivel[nivel] * rng.uniform(0.93, 1.07), 2
            )
            filas.append(
                {
                    "empleado_id": f"E-{emp:03d}",
                    "area": area,
                    "nivel": nivel,
                    "region": regiones[k % 4],
                    "salario": salario,
                    "antiguedad_meses": rng.randint(3, 96),
                }
            )
            emp += 1
    return pd.DataFrame(filas)


# ===================================================================
# envios — 63 filas con conteos fijos por transportista
# ===================================================================
def build_envios() -> pd.DataFrame:
    rng = random.Random(SEED + 4)

    # Conteos EXACTOS. LogiNorte queda deliberadamente por debajo del
    # umbral de 8 envios que usan dos tareas difíciles.
    conteos = {
        "AndesCargo": 18,
        "RutaSur": 15,
        "PeruExpress": 14,
        "TransPacifico": 11,
        "LogiNorte": 5,
    }
    costo_base = {
        "AndesCargo": 142.0,
        "RutaSur": 118.0,
        "PeruExpress": 165.0,
        "TransPacifico": 131.0,
        "LogiNorte": 97.0,
    }
    dias_base = {
        "AndesCargo": 4,
        "RutaSur": 6,
        "PeruExpress": 3,
        "TransPacifico": 5,
        "LogiNorte": 7,
    }
    ciudades = ["Lima", "Arequipa", "Trujillo", "Cusco", "Piura", "Iquitos", "Tacna"]

    filas = []
    env = 1
    for transportista, n in conteos.items():
        for k in range(n):
            origen = ciudades[k % len(ciudades)]
            destino = ciudades[(k + 3) % len(ciudades)]
            # Estado deterministico por posicion global, no aleatorio.
            if env % 9 == 0:
                estado = "devuelto"
            elif env % 5 == 0:
                estado = "en_transito"
            else:
                estado = "entregado"
            filas.append(
                {
                    "envio_id": f"S-{env:03d}",
                    "transportista": transportista,
                    "origen": origen,
                    "destino": destino,
                    "costo": round(costo_base[transportista] * rng.uniform(0.85, 1.15), 2),
                    "dias_entrega": max(1, dias_base[transportista] + rng.randint(-2, 3)),
                    "estado": estado,
                }
            )
            env += 1
    return pd.DataFrame(filas)


BUILDERS = {
    "ventas_sucursales": build_ventas_sucursales,
    "sensores_planta": build_sensores_planta,
    "empleados": build_empleados,
    "envios": build_envios,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenera los CSV aunque ya existan (INVALIDA las respuestas correctas).",
    )
    args = parser.parse_args()

    for name, builder in BUILDERS.items():
        path = DATA_DIR / f"{name}.csv"
        if path.exists() and not args.force:
            print(f"[omitido]  {path.name} ya existe")
            continue
        df = builder()
        df.to_csv(path, index=False, encoding="utf-8")
        print(f"[escrito]  {path.name}  ({len(df)} filas, {len(df.columns)} columnas)")


if __name__ == "__main__":
    main()
