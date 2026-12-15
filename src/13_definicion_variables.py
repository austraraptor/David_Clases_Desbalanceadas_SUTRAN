
from pathlib import Path

import pandas as pd

RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_CSV = (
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

# Variable objetivo
objetivo = "CLASE_FATAL"

# Variables predictoras
variables_categoricas = [
    "DEPARTAMENTO",
    "CODIGO_VÍA",
    "MODALIDAD"
]

variables_numericas = [
    "ANIO",
    "KILOMETRO",
    "MES_SIN",
    "MES_COS",
    "DIA_SIN",
    "DIA_COS",
    "HORA_SIN",
    "HORA_COS",
    "MINUTO_SIN",
    "MINUTO_COS"
]

predictoras = (
    variables_categoricas
    + variables_numericas
)

X = df[predictoras].copy()
y = df[objetivo].copy()

print("=" * 60)
print("DEFINICION DE VARIABLES PARA MODELADO")
print("=" * 60)

print("\n1. VARIABLES CATEGORICAS:")
print(variables_categoricas)

print("\n2. VARIABLES NUMERICAS:")
print(variables_numericas)

print("\n3. VARIABLES EXCLUIDAS:")
print([
    "FECHA_CORTE",
    "FALLECIDOS",
    "HERIDOS",
    "FECHA",
    "HORA"
])

print("\n4. DIMENSIONES DE X:")
print(X.shape)

print("\n5. DIMENSIONES DE y:")
print(y.shape)

print("\n6. DISTRIBUCION DE LA VARIABLE OBJETIVO:")
print(y.value_counts())

print("\n7. VALORES FALTANTES EN PREDICTORAS:")
print(X.isna().sum())

print("\n8. VERIFICACION DE FUGA DE INFORMACION:")
print("FALLECIDOS en X:", "FALLECIDOS" in X.columns)
print("HERIDOS en X:", "HERIDOS" in X.columns)
print("CLASE_FATAL en X:", "CLASE_FATAL" in X.columns)

print("\nDEFINICION COMPLETADA")
