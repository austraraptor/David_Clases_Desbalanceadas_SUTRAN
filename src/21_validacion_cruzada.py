
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

# ============================================================
# 1. CARGA Y PREPARACION DE DATOS
# ============================================================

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

# Se conserva la misma division del 80 % y 20 %.
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("=" * 70)
print("VALIDACION CRUZADA ESTRATIFICADA - 5 FOLDS")
print("=" * 70)

print("\n1. DATOS UTILIZADOS")
print("Entrenamiento:", X_train.shape)
print("Prueba reservada:", X_test.shape)
print("\nDistribucion del entrenamiento:")
print(y_train.value_counts().sort_index())


# ============================================================
# 2. FUNCIONES DE PREPROCESAMIENTO
# ============================================================

def crear_preprocesador_onehot():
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

    return ColumnTransformer(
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


def crear_preprocesador_smotenc():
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
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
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


# ============================================================
# 3. DEFINICION DE LOS CINCO MODELOS
# ============================================================

def crear_modelo_base():
    return Pipeline(
        steps=[
            ("preprocesamiento", crear_preprocesador_onehot()),
            (
                "clasificador",
                LogisticRegression(
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )


def crear_modelo_class_weight():
    return Pipeline(
        steps=[
            ("preprocesamiento", crear_preprocesador_onehot()),
            (
                "clasificador",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )


def crear_modelo_undersampling():
    return ImbPipeline(
        steps=[
            ("preprocesamiento", crear_preprocesador_onehot()),
            ("balanceo", RandomUnderSampler(random_state=42)),
            (
                "clasificador",
                LogisticRegression(
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )


def crear_modelo_oversampling():
    return ImbPipeline(
        steps=[
            ("preprocesamiento", crear_preprocesador_onehot()),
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


def crear_modelo_smotenc():
    indices_categoricos = [10, 11, 12]

    preprocesador_final = ColumnTransformer(
        transformers=[
            ("numericas", "passthrough", list(range(10))),
            (
                "categoricas",
                OneHotEncoder(handle_unknown="ignore"),
                indices_categoricos,
            ),
        ]
    )

    return ImbPipeline(
        steps=[
            ("preprocesamiento_mixto", crear_preprocesador_smotenc()),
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


modelos = {
    "Base": crear_modelo_base(),
    "Class Weight": crear_modelo_class_weight(),
    "Under-Sampling": crear_modelo_undersampling(),
    "Over-Sampling": crear_modelo_oversampling(),
    "SMOTENC": crear_modelo_smotenc(),
}


# ============================================================
# 4. CONFIGURACION DE VALIDACION CRUZADA
# ============================================================

validacion = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

metricas = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "average_precision": "average_precision",
}


# ============================================================
# 5. EVALUACION DE LOS CINCO MODELOS
# ============================================================

resultados = []

print("\n2. INICIANDO VALIDACION CRUZADA")
print("Particiones: 5")
print("Balanceo aplicado dentro de cada particion de entrenamiento.")

for nombre, modelo in modelos.items():
    print(f"\nEvaluando: {nombre}...")

    evaluacion = cross_validate(
        modelo,
        X_train,
        y_train,
        cv=validacion,
        scoring=metricas,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )

    fila = {"Modelo": nombre}

    for metrica in metricas:
        valores = evaluacion[f"test_{metrica}"]

        fila[f"{metrica}_media"] = valores.mean()
        fila[f"{metrica}_desviacion"] = valores.std()

    resultados.append(fila)

    print("Recall promedio:", round(fila["recall_media"], 4))
    print("F1 promedio:", round(fila["f1_media"], 4))
    print(
        "Balanced Accuracy promedio:",
        round(fila["balanced_accuracy_media"], 4),
    )


# ============================================================
# 6. TABLA GENERAL DE RESULTADOS
# ============================================================

resultados_df = pd.DataFrame(resultados)

columnas = [
    "Modelo",
    "accuracy_media",
    "balanced_accuracy_media",
    "precision_media",
    "recall_media",
    "f1_media",
    "average_precision_media",
]

tabla = resultados_df[columnas].copy()

tabla = tabla.rename(
    columns={
        "accuracy_media": "Accuracy",
        "balanced_accuracy_media": "Balanced Accuracy",
        "precision_media": "Precision fatal",
        "recall_media": "Recall fatal",
        "f1_media": "F1 fatal",
        "average_precision_media": "PR-AUC",
    }
)

print("\n" + "=" * 100)
print("3. RESULTADOS PROMEDIO DE VALIDACION CRUZADA")
print("=" * 100)
print(tabla.round(4).to_string(index=False))


# ============================================================
# 7. VARIABILIDAD ENTRE PARTICIONES
# ============================================================

print("\n" + "=" * 100)
print("4. DESVIACION ESTANDAR ENTRE LAS CINCO PARTICIONES")
print("=" * 100)

columnas_desviacion = [
    "Modelo",
    "balanced_accuracy_desviacion",
    "precision_desviacion",
    "recall_desviacion",
    "f1_desviacion",
    "average_precision_desviacion",
]

tabla_desviacion = resultados_df[columnas_desviacion].rename(
    columns={
        "balanced_accuracy_desviacion": "Desv. Balanced Accuracy",
        "precision_desviacion": "Desv. Precision",
        "recall_desviacion": "Desv. Recall",
        "f1_desviacion": "Desv. F1",
        "average_precision_desviacion": "Desv. PR-AUC",
    }
)

print(tabla_desviacion.round(4).to_string(index=False))


# ============================================================
# 8. GUARDAR RESULTADOS
# ============================================================

RUTA_RESULTADOS = RUTA_BASE / "resultados"
RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

ruta_salida = RUTA_RESULTADOS / "G02_validacion_cruzada.csv"

resultados_df.to_csv(
    ruta_salida,
    index=False,
    encoding="utf-8-sig",
)

print("\nRESULTADOS GUARDADOS EN:")
print(ruta_salida)

print("\n" + "=" * 70)
print("VALIDACION CRUZADA FINALIZADA CORRECTAMENTE")
print("=" * 70)
