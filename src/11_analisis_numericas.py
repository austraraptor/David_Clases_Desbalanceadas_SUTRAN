
from pathlib import Path

import pandas as pd

RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_CSV = (
    RUTA_BASE
    / "data"
    / "procesado"
    / "accidentes_sutran_temporal.csv"
)

df = pd.read_csv(
    RUTA_CSV,
    encoding="utf-8-sig",
    sep=";"
)

variables = [
    "ANIO",
    "MES",
    "DIA_SEMANA",
    "HORA_DIA",
    "MINUTO",
    "KILOMETRO"
]

print("=" * 65)
print("ANALISIS DE VARIABLES NUMERICAS")
print("=" * 65)

for columna in variables:
    print(f"\n{'=' * 50}")
    print(f"VARIABLE: {columna}")
    print(f"{'=' * 50}")

    print(
        df[columna].describe().round(2).to_string()
    )

    print("\nValores faltantes:", df[columna].isna().sum())

# Comparar kilometraje según clase
print("\n" + "=" * 65)
print("KILOMETRAJE SEGUN CLASE DEL ACCIDENTE")
print("=" * 65)

print(
    df.groupby("CLASE_FATAL")["KILOMETRO"]
    .describe()
    .round(2)
)

print("\nANALISIS COMPLETADO")
