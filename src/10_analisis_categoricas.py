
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
    "DEPARTAMENTO",
    "CODIGO_VÍA",
    "MODALIDAD"
]

print("=" * 65)
print("ANALISIS DE VARIABLES CATEGORICAS")
print("=" * 65)

for columna in variables:
    print(f"\n{'=' * 50}")
    print(f"VARIABLE: {columna}")
    print(f"{'=' * 50}")

    print("Categorías diferentes:", df[columna].nunique())

    print("\nFrecuencias:")
    print(
        df[columna]
        .value_counts(dropna=False)
        .head(20)
        .to_string()
    )

    print("\nCantidad de categorías con menos de 10 registros:")
    frecuencias = df[columna].value_counts()
    print((frecuencias < 10).sum())

print("\nANALISIS COMPLETADO")
