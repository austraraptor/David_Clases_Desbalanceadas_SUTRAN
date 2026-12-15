
from pathlib import Path

import pandas as pd

RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_CSV = RUTA_BASE / "data" / "procesado" / "accidentes_sutran_limpio.csv"

df = pd.read_csv(RUTA_CSV, encoding="utf-8-sig", sep=";")

print("=" * 60)
print("REVISION DE VALORES DESCONOCIDOS")
print("=" * 60)

# Registros sin información de fallecidos
print("\n1. REGISTROS SIN FALLECIDOS REGISTRADOS")

fallecidos = pd.to_numeric(df["FALLECIDOS"], errors="coerce")
print(df[fallecidos.isna()].to_string(index=False))

# Valores de kilómetros que no se pueden convertir
print("\n2. VALORES NO NUMERICOS EN KILOMETRO")

kilometro = pd.to_numeric(df["KILOMETRO"], errors="coerce")
print(df.loc[kilometro.isna(), "KILOMETRO"].value_counts(dropna=False))

# Valores de heridos que no se pueden convertir
print("\n3. VALORES NO NUMERICOS EN HERIDOS")

heridos = pd.to_numeric(df["HERIDOS"], errors="coerce")
print(df.loc[heridos.isna(), "HERIDOS"].value_counts(dropna=False))

# Valores especiales en hora
print("\n4. VALORES DE HORA MAS FRECUENTES")

print(df["HORA"].value_counts(dropna=False).head(15))

# Departamentos escritos de distintas formas
print("\n5. DEPARTAMENTOS REGISTRADOS")

print(df["DEPARTAMENTO"].value_counts(dropna=False).to_string())

print("\nREVISION COMPLETADA")
