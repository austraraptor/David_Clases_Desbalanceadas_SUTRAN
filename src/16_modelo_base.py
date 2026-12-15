
from pathlib import Path

import pandas as pd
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

# ============================================================
# 1. CARGAR DATOS
# ============================================================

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


# ============================================================
# 2. DEFINIR VARIABLES
# ============================================================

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

X = df[
    variables_categoricas + variables_numericas
].copy()

y = df[objetivo].copy()


# ============================================================
# 3. DIVISION ESTRATIFICADA
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)


# ============================================================
# 4. PREPROCESAMIENTO NUMERICO
# ============================================================

procesamiento_numerico = Pipeline(
    steps=[
        ("imputacion", SimpleImputer(strategy="median")),
        ("escalado", StandardScaler()),
    ]
)


# ============================================================
# 5. PREPROCESAMIENTO CATEGORICO
# ============================================================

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


# ============================================================
# 6. INTEGRAR PREPROCESAMIENTO
# ============================================================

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


# ============================================================
# 7. CONSTRUIR MODELO BASE
# ============================================================

modelo = Pipeline(
    steps=[
        ("preprocesamiento", preprocesador),
        (
            "clasificador",
            LogisticRegression(
                max_iter=2000,
                random_state=42,
            ),
        ),
    ]
)


# ============================================================
# 8. ENTRENAMIENTO
# ============================================================

modelo.fit(X_train, y_train)

predicciones = modelo.predict(X_test)


# ============================================================
# 9. EVALUACION
# ============================================================

print("=" * 65)
print("MODELO BASE: REGRESION LOGISTICA SIN BALANCEO")
print("=" * 65)

print("\n1. DIMENSIONES DE LOS DATOS")

print("Entrenamiento:", X_train.shape)
print("Prueba:", X_test.shape)

print("\n2. DISTRIBUCION DE CLASES EN ENTRENAMIENTO")

print(y_train.value_counts().sort_index())

print("\n3. MATRIZ DE CONFUSION")

matriz = confusion_matrix(y_test, predicciones)

print(matriz)

print("\n4. METRICAS DE EVALUACION")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predicciones), 4),
)

print(
    "Balanced Accuracy:",
    round(balanced_accuracy_score(y_test, predicciones), 4),
)

print(
    "Precision clase fatal:",
    round(
        precision_score(
            y_test,
            predicciones,
            pos_label=1,
            zero_division=0,
        ),
        4,
    ),
)

print(
    "Recall clase fatal:",
    round(
        recall_score(
            y_test,
            predicciones,
            pos_label=1,
            zero_division=0,
        ),
        4,
    ),
)

print(
    "F1 clase fatal:",
    round(
        f1_score(
            y_test,
            predicciones,
            pos_label=1,
            zero_division=0,
        ),
        4,
    ),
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
print("MODELO BASE ENTRENADO Y EVALUADO CORRECTAMENTE")
print("=" * 65)
