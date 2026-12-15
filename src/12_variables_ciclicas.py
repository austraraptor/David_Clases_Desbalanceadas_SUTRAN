
from pathlib import Path

import numpy as np
import pandas as pd

RUTA_BASE = Path(__file__).resolve().parent.parent

RUTA_CSV = (
    RUTA_BASE
    / "data"
    / "procesado"
    / "accidentes_sutran_temporal.csv"
)

RUTA_SALIDA = (
    RUTA_BASE
    / "data"
    / "procesado"
    / "accidentes_sutran_modelado.csv"
)

df = pd.read_csv(
    RUTA_CSV,
    encoding="utf-8-sig",
    sep=";"
)

print("=" * 60)
print("CREACION DE VARIABLES CICLICAS")
print("=" * 60)

# Mes: ciclo de 12 meses
df["MES_SIN"] = np.sin(2 * np.pi * (df["MES"] - 1) / 12)
df["MES_COS"] = np.cos(2 * np.pi * (df["MES"] - 1) / 12)

# Dia de semana: ciclo de 7 dias
df["DIA_SIN"] = np.sin(2 * np.pi * df["DIA_SEMANA"] / 7)
df["DIA_COS"] = np.cos(2 * np.pi * df["DIA_SEMANA"] / 7)

# Hora: ciclo de 24 horas
df["HORA_SIN"] = np.sin(2 * np.pi * df["HORA_DIA"] / 24)
df["HORA_COS"] = np.cos(2 * np.pi * df["HORA_DIA"] / 24)

# Minuto: ciclo de 60 minutos
df["MINUTO_SIN"] = np.sin(2 * np.pi * df["MINUTO"] / 60)
df["MINUTO_COS"] = np.cos(2 * np.pi * df["MINUTO"] / 60)

# Eliminar componentes originales que ya fueron representados
df = df.drop(
    columns=[
        "MES",
        "DIA_SEMANA",
        "HORA_DIA",
        "MINUTO"
    ]
)

print("\n1. VARIABLES CICLICAS CREADAS:")
print([
    "MES_SIN", "MES_COS",
    "DIA_SIN", "DIA_COS",
    "HORA_SIN", "HORA_COS",
    "MINUTO_SIN", "MINUTO_COS"
])

print("\n2. PRIMEROS REGISTROS:")
print(df.head().to_string(index=False))

print("\n3. DIMENSIONES:")
print(df.shape)

print("\n4. VALORES FALTANTES:")
print(df.isna().sum())

df.to_csv(
    RUTA_SALIDA,
    index=False,
    encoding="utf-8-sig",
    sep=";"
)

print("\nBASE GUARDADA EN:")
print(RUTA_SALIDA)

print("\nTRANSFORMACION COMPLETADA")
