
from pathlib import Path

import pandas as pd

RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_CSV = (
    RUTA_BASE
    / "data"
    / "procesado"
    / "accidentes_sutran_preparado.csv"
)

df = pd.read_csv(
    RUTA_CSV,
    encoding="utf-8-sig",
    sep=";"
)

print("=" * 60)
print("ANALISIS DE VALORES FALTANTES")
print("=" * 60)

columnas = [
    "HORA",
    "DEPARTAMENTO",
    "CODIGO_VÍA",
    "KILOMETRO",
    "MODALIDAD",
    "HERIDOS"
]

print("\n1. CANTIDAD Y PORCENTAJE DE FALTANTES")

for columna in columnas:
    cantidad = df[columna].isna().sum()
    porcentaje = df[columna].isna().mean() * 100

    print(
        f"{columna}: {cantidad} "
        f"({porcentaje:.2f}%)"
    )

print("\n2. FALTANTES SEGUN LA CLASE DEL ACCIDENTE")

for columna in columnas:
    print(f"\n{columna}")
    tabla = pd.crosstab(
        df[columna].isna(),
        df["CLASE_FATAL"],
        margins=True
    )
    tabla.index = tabla.index.map(
        {True: "Faltante", False: "Disponible", "All": "Total"}
    )
    print(tabla)

print("\n3. REGISTROS CON ALGUN VALOR FALTANTE")

filas = df[columnas].isna().any(axis=1)

print("Registros afectados:", filas.sum())
print("Registros completos:", (~filas).sum())

print("\nANALISIS COMPLETADO")
