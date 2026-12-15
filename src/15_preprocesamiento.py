from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

# Procesamiento de variables numéricas
procesamiento_numerico = Pipeline(
    steps=[
        ("imputacion", SimpleImputer(strategy="median")),
        ("escalado", StandardScaler())
    ]
)

# Procesamiento de variables categóricas
procesamiento_categorico = Pipeline(
    steps=[
        (
            "imputacion",
            SimpleImputer(
                strategy="constant",
                fill_value="DESCONOCIDO"
            )
        ),
        (
            "codificacion",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=10
            )
        )
    ]
)

# Integración de los procesamientos
preprocesador = ColumnTransformer(
    transformers=[
        (
            "numericas",
            procesamiento_numerico,
            variables_numericas
        ),
        (
            "categoricas",
            procesamiento_categorico,
            variables_categoricas
        )
    ]
)

# Separar predictores y objetivo
X = df[
    variables_categoricas + variables_numericas
].copy()

y = df[objetivo].copy()

print("=" * 60)
print("CONFIGURACION DEL PREPROCESAMIENTO")
print("=" * 60)

print("\nVARIABLES NUMERICAS:", len(variables_numericas))
print("VARIABLES CATEGORICAS:", len(variables_categoricas))
print("TOTAL DE PREDICTORAS:", X.shape[1])

print("\nIMPUTACION NUMERICA: MEDIANA")
print("ESCALADO NUMERICO: STANDARD SCALER")
print("IMPUTACION CATEGORICA: DESCONOCIDO")
print("CODIFICACION: ONE HOT ENCODER")
print("CATEGORIAS POCO FRECUENTES: AGRUPACION")

print("\nPREPROCESADOR CONFIGURADO CORRECTAMENTE")
print("Todavía no se ajusta con los datos.")