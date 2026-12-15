
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_CSV = (
    RUTA_BASE
    / "data"
    / "procesado"
    / "accidentes_sutran_modelado.csv"
)

df = pd.read_csv(RUTA_CSV, encoding="utf-8-sig", sep=";")

objetivo = "CLASE_FATAL"

variables_categoricas = [
    "DEPARTAMENTO",
    "CODIGO_VÍA",
    "MODALIDAD",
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
    "MINUTO_COS",
]

X = df[variables_categoricas + variables_numericas].copy()
y = df[objetivo].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

procesamiento_numerico = Pipeline(
    steps=[
        ("imputacion", SimpleImputer(strategy="median")),
        ("escalado", StandardScaler()),
    ]
)

procesamiento_categorico = Pipeline(
    steps=[
        (
            "imputacion",
            SimpleImputer(
                strategy="constant",
                fill_value="DESCONOCIDO",
            ),
        ),
        (
            "codificacion",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=10,
            ),
        ),
    ]
)

preprocesador = ColumnTransformer(
    transformers=[
        (
            "numericas",
            procesamiento_numerico,
            variables_numericas,
        ),
        (
            "categoricas",
            procesamiento_categorico,
            variables_categoricas,
        ),
    ]
)

modelo = ImbPipeline(
    steps=[
        ("preprocesamiento", preprocesador),
        ("balanceo", RandomOverSampler(random_state=42)),
        (
            "clasificador",
            LogisticRegression(
                max_iter=2000,
                random_state=42,
            ),
        ),
    ]
)

print("=" * 65)
print("REGRESION LOGISTICA CON RANDOM OVER-SAMPLING")
print("=" * 65)

print("\n1. DISTRIBUCION ORIGINAL DEL ENTRENAMIENTO")
print(y_train.value_counts().sort_index())

X_train_procesado = preprocesador.fit_transform(X_train)
X_train_balanceado, y_train_balanceado = RandomOverSampler(
    random_state=42
).fit_resample(X_train_procesado, y_train)

print("\n2. DISTRIBUCION DESPUES DEL OVER-SAMPLING")
print(y_train_balanceado.value_counts().sort_index())

modelo.fit(X_train, y_train)

predicciones = modelo.predict(X_test)

print("\n3. MATRIZ DE CONFUSION")
print(confusion_matrix(y_test, predicciones))

print("\n4. METRICAS DE EVALUACION")
print(f"Accuracy: {accuracy_score(y_test, predicciones):.4f}")
print(
    f"Balanced Accuracy: "
    f"{balanced_accuracy_score(y_test, predicciones):.4f}"
)
print(
    f"Precision clase fatal: "
    f"{precision_score(y_test, predicciones, zero_division=0):.4f}"
)
print(
    f"Recall clase fatal: "
    f"{recall_score(y_test, predicciones, zero_division=0):.4f}"
)
print(
    f"F1 clase fatal: "
    f"{f1_score(y_test, predicciones, zero_division=0):.4f}"
)

print("\n5. INFORME DE CLASIFICACION")
print(
    classification_report(
        y_test,
        predicciones,
        target_names=["No fatal", "Fatal"],
        zero_division=0,
    )
)

print("\n" + "=" * 65)
print("MODELO OVER-SAMPLING EVALUADO CORRECTAMENTE")
print("=" * 65)
