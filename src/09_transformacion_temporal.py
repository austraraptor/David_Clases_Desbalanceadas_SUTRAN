
from pathlib import Path

import pandas as pd

RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_CSV = (
    RUTA_BASE
    / "data"
    / "procesado"
    / "accidentes_sutran_preparado.csv"
)

RUTA_SALIDA = (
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

print("=" * 60)
print("TRANSFORMACION DE VARIABLES TEMPORALES")
print("=" * 60)

# Convertir fecha
fecha = pd.to_datetime(
    df["FECHA"].astype("Int64").astype("string"),
    format="%Y%m%d",
    errors="coerce"
)

# Extraer componentes de fecha
df["ANIO"] = fecha.dt.year
df["MES"] = fecha.dt.month
df["DIA_SEMANA"] = fecha.dt.dayofweek

# Convertir hora
hora = pd.to_datetime(
    df["HORA"],
    format="%H:%M",
    errors="coerce"
)

# Extraer componentes de hora
df["HORA_DIA"] = hora.dt.hour
df["MINUTO"] = hora.dt.minute

# Eliminar variables originales y metadatos
df = df.drop(
    columns=["FECHA_CORTE", "FECHA", "HORA"]
)

print("\n1. NUEVAS VARIABLES:")
print(df[[
    "ANIO",
    "MES",
    "DIA_SEMANA",
    "HORA_DIA",
    "MINUTO"
]].head(10).to_string(index=False))

print("\n2. VALORES FALTANTES:")
print(df.isna().sum())

print("\n3. DIMENSIONES DE LA BASE:")
print(df.shape)

# Guardar
df.to_csv(
    RUTA_SALIDA,
    index=False,
    encoding="utf-8-sig",
    sep=";"
)

print("\nBASE TRANSFORMADA GUARDADA EN:")
print(RUTA_SALIDA)

print("\nTRANSFORMACION COMPLETADA")
