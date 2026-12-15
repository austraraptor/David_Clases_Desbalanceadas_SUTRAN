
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
print("REVISION DE FECHAS Y HORAS")
print("=" * 60)

# Convertir fecha
fecha = pd.to_datetime(
    df["FECHA"].astype("Int64").astype("string"),
    format="%Y%m%d",
    errors="coerce"
)

print("\n1. RANGO DE FECHAS")
print("Fecha inicial:", fecha.min())
print("Fecha final:", fecha.max())
print("Fechas no validas:", fecha.isna().sum())

# Convertir hora
hora = pd.to_datetime(
    df["HORA"],
    format="%H:%M",
    errors="coerce"
)

print("\n2. REVISION DE HORAS")
print("Horas validas:", hora.notna().sum())
print("Horas no validas o faltantes:", hora.isna().sum())

print("\n3. DISTRIBUCION POR HORA DEL DIA")
print(
    hora.dt.hour
    .value_counts()
    .sort_index()
    .to_string()
)

print("\n4. DISTRIBUCION POR DIA DE LA SEMANA")
dias = fecha.dt.day_name()
print(dias.value_counts().to_string())

print("\nREVISION COMPLETADA")
