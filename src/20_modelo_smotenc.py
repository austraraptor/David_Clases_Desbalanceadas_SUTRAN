
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTENC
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
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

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

# Preparación de variables numéricas
procesamiento_numerico = Pipeline(
    steps=[
        ("imputacion", SimpleImputer(strategy="median")),
        ("escalado", StandardScaler()),
    ]
)

# Preparación de variables categóricas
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
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
    ]
)

# Primero: transformar datos para SMOTENC
preprocesador_mixto = ColumnTransformer(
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
    ],
    verbose_feature_names_out=False,
)

# Las 10 primeras columnas son numéricas.
# Las columnas 10, 11 y 12 son categóricas.
indices_categoricos = [10, 11, 12]

# Segundo: volver a codificar las categorías después de SMOTENC
preprocesador_final = ColumnTransformer(
    transformers=[
        (
            "numericas",
            "passthrough",
            list(range(10)),
        ),
        (
            "categoricas",
            OneHotEncoder(handle_unknown="ignore"),
            indices_categoricos,
        ),
    ]
)

# Modelo completo
modelo = ImbPipeline(
    steps=[
        ("preprocesamiento_mixto", preprocesador_mixto),
        (
            "balanceo",
            SMOTENC(
                categorical_features=indices_categoricos,
                random_state=42,
                k_neighbors=5,
            ),
        ),
        ("codificacion_final", preprocesador_final),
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
print("REGRESION LOGISTICA CON SMOTENC")
print("=" * 65)

print("\n1. DISTRIBUCION ORIGINAL DEL ENTRENAMIENTO")
print(y_train.value_counts().sort_index())

# Comprobación de la distribución después de SMOTENC
X_train_transformado = preprocesador_mixto.fit_transform(X_train)

X_balanceado, y_balanceado = SMOTENC(
    categorical_features=indices_categoricos,
    random_state=42,
    k_neighbors=5,
).fit_resample(X_train_transformado, y_train)

print("\n2. DISTRIBUCION DESPUES DE SMOTENC")
print(y_balanceado.value_counts().sort_index())

print("\n3. ENTRENAMIENTO DEL MODELO")

modelo.fit(X_train, y_train)

predicciones = modelo.predict(X_test)

print("\n4. MATRIZ DE CONFUSION")
print(confusion_matrix(y_test, predicciones))

print("\n5. METRICAS DE EVALUACION")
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

print("\n6. INFORME DE CLASIFICACION")
print(
    classification_report(
        y_test,
        predicciones,
        target_names=["No fatal", "Fatal"],
        zero_division=0,
    )
)

print("\n" + "=" * 65)
print("MODELO SMOTENC EVALUADO CORRECTAMENTE")
print("=" * 65)
