
from pathlib import Path

import pandas as pd

# Rutas
RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_CSV = RUTA_BASE / "data" / "procesado" / "accidentes_sutran_limpio.csv"

# Cargar datos
df = pd.read_csv(
    RUTA_CSV,
    encoding="utf-8-sig",
    sep=";"
)

# Convertir variables numéricas
for columna in ["KILOMETRO", "FALLECIDOS", "HERIDOS"]:
    df[columna] = pd.to_numeric(df[columna], errors="coerce")

print("=" * 60)
print("ANÁLISIS DE VARIABLES DEL DATASET SUTRAN")
print("=" * 60)

print("\n1. VALORES ÚNICOS POR VARIABLE")

for columna in df.columns:
    print(f"{columna}: {df[columna].nunique()}")

print("\n2. DISTRIBUCIÓN DE MODALIDADES")
print(df["MODALIDAD"].value_counts(dropna=False).to_string())

print("\n3. DISTRIBUCIÓN POR DEPARTAMENTO")
print(df["DEPARTAMENTO"].value_counts(dropna=False).to_string())

print("\n4. DISTRIBUCIÓN DE FALLECIDOS")
print(df["FALLECIDOS"].value_counts(dropna=False).sort_index().to_string())

print("\n5. DISTRIBUCIÓN DE HERIDOS")
print(df["HERIDOS"].value_counts(dropna=False).sort_index().to_string())

print("\n6. VALORES FALTANTES DESPUÉS DE CONVERTIR")
print(df[["KILOMETRO", "FALLECIDOS", "HERIDOS"]].isnull().sum())

print("\n7. TIPOS DE DATOS")
print(df.dtypes)

print("\n" + "=" * 60)
print("ANÁLISIS COMPLETADO")
print("=" * 60)
