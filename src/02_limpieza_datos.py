
from pathlib import Path

import pandas as pd

# Rutas del proyecto
RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_CSV = RUTA_BASE / "data" / "original" / "accidentes_sutran.csv"
RUTA_PROCESADA = RUTA_BASE / "data" / "procesado"
RUTA_PROCESADA.mkdir(parents=True, exist_ok=True)

# Cargar base original
df = pd.read_csv(
    RUTA_CSV,
    encoding="latin-1",
    sep=";"
)

print("REGISTROS ORIGINALES:", len(df))

# Identificar duplicados exactos
duplicados = df.duplicated().sum()
print("DUPLICADOS EXACTOS:", duplicados)

# Eliminar duplicados exactos
df_limpio = df.drop_duplicates().copy()

print("REGISTROS DESPUÉS DE LIMPIAR:", len(df_limpio))

# Guardar base procesada
ruta_salida = RUTA_PROCESADA / "accidentes_sutran_limpio.csv"

df_limpio.to_csv(
    ruta_salida,
    index=False,
    encoding="utf-8-sig",
    sep=";"
)

print("\nBASE LIMPIA GUARDADA EN:", ruta_salida)
print("DUPLICADOS RESTANTES:", df_limpio.duplicated().sum())
