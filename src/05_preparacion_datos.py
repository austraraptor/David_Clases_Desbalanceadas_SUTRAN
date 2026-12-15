
from pathlib import Path

import pandas as pd

# Rutas del proyecto
RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_CSV = (
    RUTA_BASE
    / "data"
    / "procesado"
    / "accidentes_sutran_limpio.csv"
)

# Cargar datos
df = pd.read_csv(
    RUTA_CSV,
    encoding="utf-8-sig",
    sep=";"
)

print("=" * 60)
print("PREPARACION INICIAL DE LOS DATOS")
print("=" * 60)

# 1. Normalizar valores desconocidos
df = df.replace("N.I.", pd.NA)

# 2. Normalizar nombres de departamentos
df["DEPARTAMENTO"] = (
    df["DEPARTAMENTO"]
    .astype("string")
    .str.strip()
    .str.upper()
)

# 3. Convertir variables numéricas
for columna in ["KILOMETRO", "FALLECIDOS", "HERIDOS"]:
    df[columna] = pd.to_numeric(
        df[columna],
        errors="coerce"
    )

# 4. Eliminar registros sin información de fallecidos
registros_antes = len(df)

df = df.dropna(subset=["FALLECIDOS"]).copy()

registros_eliminados = registros_antes - len(df)

# 5. Crear variable objetivo
df["CLASE_FATAL"] = (
    df["FALLECIDOS"] > 0
).astype(int)

# 6. Mostrar resultados
print("\nREGISTROS ORIGINALES LIMPIOS:", registros_antes)
print("REGISTROS SIN FALLECIDOS EXCLUIDOS:", registros_eliminados)
print("REGISTROS VALIDOS PARA CLASIFICACION:", len(df))

print("\nDISTRIBUCION DE CLASES:")
print(
    df["CLASE_FATAL"]
    .value_counts()
    .rename(index={0: "No fatal", 1: "Fatal"})
)

print("\nPORCENTAJES:")
print(
    (
        df["CLASE_FATAL"]
        .value_counts(normalize=True) * 100
    )
    .rename(index={0: "No fatal", 1: "Fatal"})
    .round(2)
)

print("\nVALORES FALTANTES:")
print(df.isna().sum())

# 7. Guardar base preparada
RUTA_SALIDA = (
    RUTA_BASE
    / "data"
    / "procesado"
    / "accidentes_sutran_preparado.csv"
)

df.to_csv(
    RUTA_SALIDA,
    index=False,
    encoding="utf-8-sig",
    sep=";"
)

print("\nBASE PREPARADA GUARDADA EN:")
print(RUTA_SALIDA)

print("\nPREPARACION COMPLETADA")
