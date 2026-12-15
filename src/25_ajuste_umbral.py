
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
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

SEMILLA = 42
NUM_PLIEGUES = 5

# ============================================================
# 2. CARGAR Y DIVIDIR DATOS
# ============================================================

print("=" * 70)
print("PASO 25: AJUSTE DEL UMBRAL - MODELO CLASS WEIGHT")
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

print("\n1. DIMENSIONES")
print(f"Entrenamiento: {X_train.shape}")
print(f"Prueba: {X_test.shape}")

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
# 5. PROBABILIDADES OUT-OF-FOLD
# ============================================================

print("\n2. VALIDACION CRUZADA PARA AJUSTAR EL UMBRAL")

cv = StratifiedKFold(
    n_splits=NUM_PLIEGUES,
    shuffle=True,
    random_state=SEMILLA,
)

probabilidades_cv = cross_val_predict(
    modelo,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1,
)[:, 1]

print("Probabilidades de validacion cruzada calculadas.")
print(f"Cantidad de observaciones: {len(probabilidades_cv)}")

# ============================================================
# 6. EVALUAR DIFERENTES UMBRALES
# ============================================================

umbrales = np.arange(0.05, 0.96, 0.01)

resultados_umbral = []

for umbral in umbrales:
    predicciones_cv = (
        probabilidades_cv >= umbral
    ).astype(int)

    resultados_umbral.append(
        {
            "Umbral": umbral,
            "Precision": precision_score(
                y_train,
                predicciones_cv,
                zero_division=0,
            ),
            "Recall": recall_score(
                y_train,
                predicciones_cv,
                zero_division=0,
            ),
            "F1": f1_score(
                y_train,
                predicciones_cv,
                zero_division=0,
            ),
            "Balanced_Accuracy": balanced_accuracy_score(
                y_train,
                predicciones_cv,
            ),
        }
    )

tabla_umbrales = pd.DataFrame(resultados_umbral)

# Elegir el umbral que maximiza el F1 de la clase fatal.
# En caso de empate, se conserva el primer umbral encontrado.

mejor_fila = tabla_umbrales.loc[
    tabla_umbrales["F1"].idxmax()
]

umbral_optimo = float(mejor_fila["Umbral"])

print("\n3. UMBRAL SELECCIONADO")
print(f"Umbral optimo: {umbral_optimo:.2f}")
print(f"F1 en validacion: {mejor_fila['F1']:.4f}")
print(f"Recall en validacion: {mejor_fila['Recall']:.4f}")
print(
    "Precision en validacion: "
    f"{mejor_fila['Precision']:.4f}"
)
print(
    "Exactitud balanceada en validacion: "
    f"{mejor_fila['Balanced_Accuracy']:.4f}"
)

tabla_umbrales.to_csv(
    RUTA_RESULTADOS / "G08_resultados_umbrales.csv",
    index=False,
    encoding="utf-8-sig",
)

# ============================================================
# 7. ENTRENAR MODELO CON TODO EL ENTRENAMIENTO
# ============================================================

print("\n4. ENTRENAMIENTO FINAL")

modelo.fit(X_train, y_train)

probabilidades_test = modelo.predict_proba(X_test)[:, 1]

# Umbral predeterminado
predicciones_050 = (
    probabilidades_test >= 0.50
).astype(int)

# Umbral optimizado con validacion cruzada
predicciones_optimas = (
    probabilidades_test >= umbral_optimo
).astype(int)

# ============================================================
# 8. COMPARAR LOS DOS UMBRALES
# ============================================================

def calcular_metricas(nombre, reales, predicciones):
    return {
        "Configuracion": nombre,
        "Accuracy": accuracy_score(reales, predicciones),
        "Balanced_Accuracy": balanced_accuracy_score(
            reales, predicciones
        ),
        "Precision_Fatal": precision_score(
            reales, predicciones, zero_division=0
        ),
        "Recall_Fatal": recall_score(
            reales, predicciones, zero_division=0
        ),
        "F1_Fatal": f1_score(
            reales, predicciones, zero_division=0
        ),
    }


comparacion = pd.DataFrame(
    [
        calcular_metricas(
            "Umbral 0.50",
            y_test,
            predicciones_050,
        ),
        calcular_metricas(
            f"Umbral optimizado {umbral_optimo:.2f}",
            y_test,
            predicciones_optimas,
        ),
    ]
)

print("\n5. COMPARACION FINAL EN DATOS DE PRUEBA")

print(
    comparacion.to_string(
        index=False,
        float_format="%.4f",
    )
)

comparacion.to_csv(
    RUTA_RESULTADOS / "G08_comparacion_umbrales.csv",
    index=False,
    encoding="utf-8-sig",
)

# ============================================================
# 9. MATRICES DE CONFUSION
# ============================================================

matriz_050 = confusion_matrix(
    y_test,
    predicciones_050,
    labels=[0, 1],
)

matriz_optima = confusion_matrix(
    y_test,
    predicciones_optimas,
    labels=[0, 1],
)

print("\n6. MATRIZ DE CONFUSION - UMBRAL 0.50")
print(matriz_050)

print("\n7. MATRIZ DE CONFUSION - UMBRAL OPTIMIZADO")
print(matriz_optima)

# ============================================================
# 10. GRAFICO DE METRICAS SEGUN EL UMBRAL
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    tabla_umbrales["Umbral"],
    tabla_umbrales["Precision"],
    label="Precision fatal",
)

ax.plot(
    tabla_umbrales["Umbral"],
    tabla_umbrales["Recall"],
    label="Recall fatal",
)

ax.plot(
    tabla_umbrales["Umbral"],
    tabla_umbrales["F1"],
    label="F1 fatal",
)

ax.axvline(
    umbral_optimo,
    linestyle="--",
    label=f"Umbral seleccionado: {umbral_optimo:.2f}",
)

ax.set_title("Metricas de clasificacion segun el umbral")
ax.set_xlabel("Umbral de decision")
ax.set_ylabel("Valor de la metrica")
ax.set_ylim(0, 1)
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

ruta_grafico = (
    RUTA_RESULTADOS / "G08_metricas_por_umbral.png"
)

fig.savefig(
    ruta_grafico,
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# ============================================================
# 11. MATRICES DE CONFUSION COMPARATIVAS
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay(
    confusion_matrix=matriz_050,
    display_labels=["No fatal", "Fatal"],
).plot(
    ax=axes[0],
    cmap="Blues",
    colorbar=False,
    values_format="d",
)

axes[0].set_title("Umbral 0.50")

ConfusionMatrixDisplay(
    confusion_matrix=matriz_optima,
    display_labels=["No fatal", "Fatal"],
).plot(
    ax=axes[1],
    cmap="Blues",
    colorbar=False,
    values_format="d",
)

axes[1].set_title(f"Umbral optimizado: {umbral_optimo:.2f}")

fig.suptitle("Comparacion de matrices de confusion")

fig.tight_layout()

ruta_matrices = (
    RUTA_RESULTADOS / "G09_matrices_umbral.png"
)

fig.savefig(
    ruta_matrices,
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# ============================================================
# 12. FINALIZACION
# ============================================================

print("\n8. ARCHIVOS GENERADOS")

print(RUTA_RESULTADOS / "G08_resultados_umbrales.csv")
print(RUTA_RESULTADOS / "G08_comparacion_umbrales.csv")
print(ruta_grafico)
print(ruta_matrices)

print("\nAJUSTE DEL UMBRAL COMPLETADO.")
