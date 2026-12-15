
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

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

# Definir objetivo y predictores
objetivo = "CLASE_FATAL"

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

# División estratificada
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("=" * 60)
print("DIVISION DE DATOS PARA MODELADO")
print("=" * 60)

print("\n1. DIMENSIONES")

print("Entrenamiento:", X_train.shape)
print("Prueba:", X_test.shape)

print("\n2. DISTRIBUCION ORIGINAL")

print(y.value_counts())
print((y.value_counts(normalize=True) * 100).round(2))

print("\n3. DISTRIBUCION EN ENTRENAMIENTO")

print(y_train.value_counts())
print((y_train.value_counts(normalize=True) * 100).round(2))

print("\n4. DISTRIBUCION EN PRUEBA")

print(y_test.value_counts())
print((y_test.value_counts(normalize=True) * 100).round(2))

print("\n5. VERIFICACION")

print("Registros totales:", len(X_train) + len(X_test))
print("Entrenamiento:", len(X_train))
print("Prueba:", len(X_test))

print("\nDIVISION COMPLETADA")
