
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

print("=" * 65)
print("ANALISIS DE VARIABLES PREDICTORAS")
print("=" * 65)

# Variables que se estudiaran
predictoras = [
    "FECHA",
    "HORA",
    "DEPARTAMENTO",
    "CODIGO_VÍA",
    "KILOMETRO",
    "MODALIDAD"
]

# 1. Cantidad de valores diferentes
print("\n1. CANTIDAD DE VALORES UNICOS")

for columna in predictoras:
    print(
        f"{columna}: "
        f"{df[columna].nunique()} valores diferentes"
    )

# 2. Distribucion de variables categoricas
print("\n2. DEPARTAMENTOS MAS FRECUENTES")
print(df["DEPARTAMENTO"].value_counts().head(15))

print("\n3. MODALIDADES DE ACCIDENTES")
print(df["MODALIDAD"].value_counts(dropna=False))

print("\n4. CODIGOS DE VIA MAS FRECUENTES")
print(df["CODIGO_VÍA"].value_counts().head(15))

# 3. Estadisticas de kilometraje
print("\n5. ESTADISTICAS DEL KILOMETRAJE")
print(
    pd.to_numeric(
        df["KILOMETRO"],
        errors="coerce"
    ).describe()
)

# 4. Distribucion por clase y modalidad
print("\n6. MODALIDAD SEGUN CLASE DEL ACCIDENTE")
print(
    pd.crosstab(
        df["MODALIDAD"],
        df["CLASE_FATAL"],
        margins=True
    )
)

# 5. Distribucion por departamento y clase
print("\n7. DEPARTAMENTO SEGUN CLASE DEL ACCIDENTE")
print(
    pd.crosstab(
        df["DEPARTAMENTO"],
        df["CLASE_FATAL"],
        margins=True
    ).sort_values(
        by=1,
        ascending=False
    ).head(15)
)

print("\nANALISIS DE PREDICTORAS COMPLETADO")
