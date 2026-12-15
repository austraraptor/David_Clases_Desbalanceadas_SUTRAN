
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ============================================================
# 1. CONFIGURACION
# ============================================================

RAIZ = Path(__file__).resolve().parents[1]

RUTA_DATOS = (
    RAIZ / "data" / "procesado" / "accidentes_sutran_modelado.csv"
)

RUTA_RESULTADOS = RAIZ / "resultados"
RUTA_RESULTADOS.mkdir(exist_ok=True)

VARIABLE_OBJETIVO = "CLASE_FATAL"

SEMILLA = 42
NUM_PLIEGUES = 5
NUM_REPETICIONES = 5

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
# 2. CARGAR DATOS
# ============================================================

print("=" * 70)
print("PASO 28: EVALUACION DE LA ESTABILIDAD DEL MODELO")
print("=" * 70)

datos = pd.read_csv(RUTA_DATOS, sep=";")

X = datos[NUMERICAS + CATEGORICAS]
y = datos[VARIABLE_OBJETIVO].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEMILLA,
    stratify=y,
)

print("\n1. DIMENSIONES DE LOS DATOS")
print(f"Datos completos: {X.shape}")
print(f"Entrenamiento: {X_train.shape}")
print(f"Prueba reservada: {X_test.shape}")

print("\nDistribucion de clases en entrenamiento:")
print(y_train.value_counts().sort_index())

# ============================================================
# 3. PREPROCESAMIENTO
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
# 4. MODELO CLASS WEIGHT
# ============================================================

modelo = ImbPipeline(
    steps=[
        ("preprocesamiento", preprocesador),
        (
            "clasificador",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=SEMILLA,
            ),
        ),
    ]
)

# ============================================================
# 5. VALIDACION CRUZADA REPETIDA
# ============================================================

print("\n2. CONFIGURACION DE VALIDACION CRUZADA")

cv = RepeatedStratifiedKFold(
    n_splits=NUM_PLIEGUES,
    n_repeats=NUM_REPETICIONES,
    random_state=SEMILLA,
)

print(f"Numero de pliegues: {NUM_PLIEGUES}")
print(f"Numero de repeticiones: {NUM_REPETICIONES}")
print(
    "Total de evaluaciones: "
    f"{NUM_PLIEGUES * NUM_REPETICIONES}"
)

# ============================================================
# 6. METRICAS
# ============================================================

metricas = {
    "accuracy": make_scorer(accuracy_score),
    "balanced_accuracy": make_scorer(
        balanced_accuracy_score
    ),
    "precision": make_scorer(
        precision_score,
        zero_division=0,
    ),
    "recall": make_scorer(
        recall_score,
        zero_division=0,
    ),
    "f1": make_scorer(
        f1_score,
        zero_division=0,
    ),
    "average_precision": make_scorer(
        average_precision_score,
        response_method="predict_proba",
    ),
}

# ============================================================
# 7. EJECUTAR EVALUACION
# ============================================================

print("\n3. EJECUTANDO LAS 25 EVALUACIONES")

resultados = cross_validate(
    modelo,
    X_train,
    y_train,
    cv=cv,
    scoring=metricas,
    n_jobs=-1,
    return_train_score=False,
)

print("Validacion cruzada repetida completada.")

# ============================================================
# 8. TABLA DE RESULTADOS POR PLIEGUE
# ============================================================

detalle = pd.DataFrame(
    {
        "Repeticion": np.repeat(
            np.arange(1, NUM_REPETICIONES + 1),
            NUM_PLIEGUES,
        ),
        "Pliegue": np.tile(
            np.arange(1, NUM_PLIEGUES + 1),
            NUM_REPETICIONES,
        ),
        "Accuracy": resultados["test_accuracy"],
        "Balanced_Accuracy": resultados[
            "test_balanced_accuracy"
        ],
        "Precision": resultados["test_precision"],
        "Recall": resultados["test_recall"],
        "F1": resultados["test_f1"],
        "Average_Precision": resultados[
            "test_average_precision"
        ],
    }
)

detalle.to_csv(
    RUTA_RESULTADOS / "G14_estabilidad_cv_detalle.csv",
    index=False,
    encoding="utf-8-sig",
)

# ============================================================
# 9. RESUMEN DE ESTABILIDAD
# ============================================================

columnas_metricas = [
    "Accuracy",
    "Balanced_Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Average_Precision",
]

resumen = pd.DataFrame(
    {
        "Metrica": columnas_metricas,
        "Media": [
            detalle[columna].mean()
            for columna in columnas_metricas
        ],
        "Desviacion_estandar": [
            detalle[columna].std()
            for columna in columnas_metricas
        ],
        "Minimo": [
            detalle[columna].min()
            for columna in columnas_metricas
        ],
        "Maximo": [
            detalle[columna].max()
            for columna in columnas_metricas
        ],
    }
)

resumen.to_csv(
    RUTA_RESULTADOS / "G14_estabilidad_cv_resumen.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\n4. RESULTADOS DE ESTABILIDAD")

print(
    resumen.to_string(
        index=False,
        float_format="%.4f",
    )
)

# ============================================================
# 10. RESULTADOS POR REPETICION
# ============================================================

por_repeticion = detalle.groupby(
    "Repeticion"
)[columnas_metricas].mean()

print("\n5. PROMEDIO DE METRICAS POR REPETICION")

print(
    por_repeticion.to_string(
        float_format="%.4f",
    )
)

por_repeticion.to_csv(
    RUTA_RESULTADOS / "G14_promedios_por_repeticion.csv",
    encoding="utf-8-sig",
)

# ============================================================
# 11. GRAFICO DE ESTABILIDAD
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 5),
)

metricas_grafico = [
    ("Balanced_Accuracy", "Balanced Accuracy"),
    ("Recall", "Recall fatal"),
    ("F1", "F1 fatal"),
]

for ax, (columna, titulo) in zip(
    axes,
    metricas_grafico,
):
    datos_grafico = [
        detalle.loc[
            detalle["Repeticion"] == repeticion,
            columna,
        ].values
        for repeticion in range(1, NUM_REPETICIONES + 1)
    ]

    ax.boxplot(
        datos_grafico,
        tick_labels=[
            f"R{i}"
            for i in range(1, NUM_REPETICIONES + 1)
        ],
    )

    ax.set_title(titulo)
    ax.set_xlabel("Repeticiones")
    ax.set_ylabel("Valor")
    ax.grid(axis="y", alpha=0.25)

fig.suptitle(
    "Estabilidad del modelo Class Weight"
)

fig.tight_layout()

ruta_grafico = (
    RUTA_RESULTADOS / "G15_estabilidad_modelo.png"
)

fig.savefig(
    ruta_grafico,
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# ============================================================
# 12. INTERPRETACION GENERAL
# ============================================================

print("\n6. INTERPRETACION GENERAL")

for _, fila in resumen.iterrows():
    print(
        f"{fila['Metrica']}: "
        f"media={fila['Media']:.4f}, "
        f"desviacion={fila['Desviacion_estandar']:.4f}"
    )

print(
    "\nUna desviacion estandar menor indica menor "
    "variabilidad entre las evaluaciones."
)

print(
    "Esta evaluacion utiliza solamente los datos de "
    "entrenamiento. El conjunto de prueba permanece reservado."
)

# ============================================================
# 13. ARCHIVOS GENERADOS
# ============================================================

print("\n7. ARCHIVOS GENERADOS")

print(
    RUTA_RESULTADOS / "G14_estabilidad_cv_detalle.csv"
)
print(
    RUTA_RESULTADOS / "G14_estabilidad_cv_resumen.csv"
)
print(
    RUTA_RESULTADOS / "G14_promedios_por_repeticion.csv"
)
print(ruta_grafico)

print("\nEVALUACION DE ESTABILIDAD COMPLETADA.")
