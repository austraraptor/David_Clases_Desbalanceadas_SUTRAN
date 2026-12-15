
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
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

# ============================================================
# 1. CONFIGURACION
# ============================================================

RAIZ = Path(__file__).resolve().parents[1]

RUTA_DATOS = (
    RAIZ
    / "data"
    / "procesado"
    / "accidentes_sutran_modelado.csv"
)

RUTA_RESULTADOS = RAIZ / "resultados"
RUTA_RESULTADOS.mkdir(exist_ok=True)

VARIABLE_OBJETIVO = "CLASE_FATAL"

CATEGORICAS = [
    "DEPARTAMENTO",
    "CODIGO_VÍA",
    "MODALIDAD",
]

NUMERICAS = [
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

# ============================================================
# 2. CARGAR Y DIVIDIR LOS DATOS
# ============================================================

print("=" * 65)
print("EVALUACION FINAL DE MODELOS - CLASES DESBALANCEADAS")
print("=" * 65)

# IMPORTANTE: el archivo utiliza punto y coma como separador.
datos = pd.read_csv(RUTA_DATOS, sep=";")

X = datos[NUMERICAS + CATEGORICAS]
y = datos[VARIABLE_OBJETIVO].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\n1. DIMENSIONES")
print(f"Entrenamiento: {X_train.shape}")
print(f"Prueba: {X_test.shape}")

print("\n2. DISTRIBUCION DE CLASES EN PRUEBA")
print(y_test.value_counts().sort_index())

# ============================================================
# 3. PREPROCESAMIENTO GENERAL
# ============================================================

transformador_numerico = Pipeline(
    steps=[
        ("imputador", SimpleImputer(strategy="median")),
        ("escalador", StandardScaler()),
    ]
)

transformador_categorico = Pipeline(
    steps=[
        (
            "imputador",
            SimpleImputer(
                strategy="constant",
                fill_value="DESCONOCIDO",
            ),
        ),
        (
            "codificador",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=10,
            ),
        ),
    ]
)

preprocesador = ColumnTransformer(
    transformers=[
        ("numericas", transformador_numerico, NUMERICAS),
        ("categoricas", transformador_categorico, CATEGORICAS),
    ]
)

# ============================================================
# 4. FUNCION PARA CREAR MODELOS
# ============================================================

def crear_modelo(tipo):
    pasos = [
        ("preprocesamiento", preprocesador),
    ]

    if tipo == "under":
        pasos.append(
            ("balanceo", RandomUnderSampler(random_state=42))
        )

    elif tipo == "over":
        pasos.append(
            ("balanceo", RandomOverSampler(random_state=42))
        )

    if tipo == "class_weight":
        clasificador = LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )
    else:
        clasificador = LogisticRegression(
            max_iter=2000,
            random_state=42,
        )

    pasos.append(("clasificador", clasificador))

    return ImbPipeline(steps=pasos)


# ============================================================
# 5. MODELO SMOTENC
# ============================================================

def crear_modelo_smotenc():
    preprocesador_smotenc = ColumnTransformer(
        transformers=[
            ("numericas", transformador_numerico, NUMERICAS),
            (
                "categoricas",
                Pipeline(
                    steps=[
                        (
                            "imputador",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="DESCONOCIDO",
                            ),
                        ),
                        (
                            "codificador",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                CATEGORICAS,
            ),
        ],
        verbose_feature_names_out=False,
    )

    codificador_final = ColumnTransformer(
        transformers=[
            (
                "categoricas",
                OneHotEncoder(handle_unknown="ignore"),
                [10, 11, 12],
            ),
        ],
        remainder="passthrough",
    )

    return ImbPipeline(
        steps=[
            ("preprocesamiento", preprocesador_smotenc),
            (
                "balanceo",
                SMOTENC(
                    categorical_features=[10, 11, 12],
                    random_state=42,
                ),
            ),
            ("codificacion_final", codificador_final),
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
# 6. DEFINIR LOS CINCO MODELOS
# ============================================================

modelos = {
    "Base": crear_modelo("base"),
    "Class Weight": crear_modelo("class_weight"),
    "Under-Sampling": crear_modelo("under"),
    "Over-Sampling": crear_modelo("over"),
    "SMOTENC": crear_modelo_smotenc(),
}

# ============================================================
# 7. ENTRENAMIENTO Y EVALUACION FINAL
# ============================================================

resultados = []
matrices = {}

print("\n3. ENTRENAMIENTO Y EVALUACION")

for nombre, modelo in modelos.items():
    print("\n" + "-" * 65)
    print(f"MODELO: {nombre}")
    print("-" * 65)

    modelo.fit(X_train, y_train)

    predicciones = modelo.predict(X_test)

    matriz = confusion_matrix(
        y_test,
        predicciones,
        labels=[0, 1],
    )

    matrices[nombre] = matriz

    exactitud = accuracy_score(y_test, predicciones)

    exactitud_balanceada = balanced_accuracy_score(
        y_test,
        predicciones,
    )

    precision = precision_score(
        y_test,
        predicciones,
        zero_division=0,
    )

    sensibilidad = recall_score(
        y_test,
        predicciones,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predicciones,
        zero_division=0,
    )

    resultados.append(
        {
            "Modelo": nombre,
            "Accuracy": exactitud,
            "Balanced_Accuracy": exactitud_balanceada,
            "Precision_Fatal": precision,
            "Recall_Fatal": sensibilidad,
            "F1_Fatal": f1,
        }
    )

    print("\nMATRIZ DE CONFUSION")
    print(matriz)

    print("\nREPORTE DE CLASIFICACION")

    print(
        classification_report(
            y_test,
            predicciones,
            labels=[0, 1],
            target_names=["No fatal", "Fatal"],
            zero_division=0,
        )
    )

# ============================================================
# 8. TABLA COMPARATIVA FINAL
# ============================================================

tabla = pd.DataFrame(resultados)

tabla = tabla.sort_values(
    by="Balanced_Accuracy",
    ascending=False,
)

print("\n" + "=" * 65)
print("4. COMPARACION FINAL DE LOS CINCO MODELOS")
print("=" * 65)

print(
    tabla.to_string(
        index=False,
        float_format="%.4f",
    )
)

ruta_csv = RUTA_RESULTADOS / "G03_evaluacion_final.csv"

tabla.to_csv(
    ruta_csv,
    index=False,
    encoding="utf-8-sig",
)

# ============================================================
# 9. GRAFICO DE MATRICES DE CONFUSION
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(14, 9))

axes = axes.flatten()

for indice, (nombre, matriz) in enumerate(matrices.items()):
    ax = axes[indice]

    ax.imshow(matriz, cmap="Blues")

    ax.set_title(nombre)
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Valor real")

    ax.set_xticks(
        [0, 1],
        labels=["No fatal", "Fatal"],
    )

    ax.set_yticks(
        [0, 1],
        labels=["No fatal", "Fatal"],
    )

    for fila in range(2):
        for columna in range(2):
            ax.text(
                columna,
                fila,
                str(matriz[fila, columna]),
                ha="center",
                va="center",
                color="black",
                fontsize=12,
            )

fig.delaxes(axes[5])

fig.suptitle(
    "Matrices de confusion - Evaluacion final",
    fontsize=15,
)

fig.tight_layout()

ruta_grafico = (
    RUTA_RESULTADOS / "G03_matrices_confusion.png"
)

fig.savefig(
    ruta_grafico,
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# ============================================================
# 10. FINALIZACION
# ============================================================

print("\n5. ARCHIVOS GUARDADOS")
print(ruta_csv)
print(ruta_grafico)

print("\nEVALUACION FINAL COMPLETADA.")
