
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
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

# ============================================================
# 2. CARGAR DATOS
# ============================================================

print("=" * 65)
print("PASO 24: ANALISIS DE ERRORES - MODELO CLASS WEIGHT")
print("=" * 65)

datos = pd.read_csv(RUTA_DATOS, sep=";")

X = datos[NUMERICAS + CATEGORICAS]
y = datos[VARIABLE_OBJETIVO].astype(int)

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

print("\n1. DIMENSIONES")
print(f"Entrenamiento: {X_train.shape}")
print(f"Prueba: {X_test.shape}")

# ============================================================
# 4. PREPROCESAMIENTO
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
# 5. MODELO CLASS WEIGHT
# ============================================================

modelo = ImbPipeline(
    steps=[
        ("preprocesamiento", preprocesador),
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

modelo.fit(X_train, y_train)

predicciones = modelo.predict(X_test)

# ============================================================
# 6. MATRIZ DE CONFUSION
# ============================================================

matriz = confusion_matrix(
    y_test,
    predicciones,
    labels=[0, 1],
)

tn, fp, fn, tp = matriz.ravel()

print("\n2. MATRIZ DE CONFUSION")
print(matriz)

print("\n3. DESCOMPOSICION DE RESULTADOS")

print(f"Verdaderos negativos (TN): {tn}")
print(f"Falsos positivos (FP): {fp}")
print(f"Falsos negativos (FN): {fn}")
print(f"Verdaderos positivos (TP): {tp}")

# ============================================================
# 7. IDENTIFICAR ERRORES
# ============================================================

errores = X_test.copy()

errores["CLASE_REAL"] = y_test
errores["CLASE_PREDICHA"] = predicciones

errores["TIPO_RESULTADO"] = "Correcto"

errores.loc[
    (errores["CLASE_REAL"] == 0)
    & (errores["CLASE_PREDICHA"] == 1),
    "TIPO_RESULTADO",
] = "Falso positivo"

errores.loc[
    (errores["CLASE_REAL"] == 1)
    & (errores["CLASE_PREDICHA"] == 0),
    "TIPO_RESULTADO",
] = "Falso negativo"

errores.loc[
    (errores["CLASE_REAL"] == 1)
    & (errores["CLASE_PREDICHA"] == 1),
    "TIPO_RESULTADO",
] = "Verdadero positivo"

errores.loc[
    (errores["CLASE_REAL"] == 0)
    & (errores["CLASE_PREDICHA"] == 0),
    "TIPO_RESULTADO",
] = "Verdadero negativo"

errores.to_csv(
    RUTA_RESULTADOS / "G06_resultados_clasificacion.csv",
    index=False,
    encoding="utf-8-sig",
)

solo_errores = errores[
    errores["CLASE_REAL"] != errores["CLASE_PREDICHA"]
].copy()

solo_errores.to_csv(
    RUTA_RESULTADOS / "G06_registros_mal_clasificados.csv",
    index=False,
    encoding="utf-8-sig",
)

# ============================================================
# 8. RESUMEN DE ERRORES
# ============================================================

resumen = (
    errores["TIPO_RESULTADO"]
    .value_counts()
    .reindex(
        [
            "Verdadero negativo",
            "Falso positivo",
            "Falso negativo",
            "Verdadero positivo",
        ],
        fill_value=0,
    )
)

print("\n4. RESUMEN DE CLASIFICACION")
print(resumen.to_string())

print("\n5. PORCENTAJE DE ERRORES")
print(f"Falsos positivos: {fp / len(y_test) * 100:.2f}%")
print(f"Falsos negativos: {fn / len(y_test) * 100:.2f}%")

print("\n6. CASOS FATALES DETECTADOS")
print(f"Casos fatales reales: {tp + fn}")
print(f"Casos fatales identificados: {tp}")
print(f"Casos fatales no identificados: {fn}")

# ============================================================
# 9. GRAFICO DE MATRIZ DE CONFUSION
# ============================================================

fig, ax = plt.subplots(figsize=(7, 6))

visualizacion = ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=["No fatal", "Fatal"],
)

visualizacion.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False,
)

ax.set_title("Matriz de confusion - Modelo Class Weight")

fig.tight_layout()

ruta_grafico = (
    RUTA_RESULTADOS / "G06_matriz_confusion_class_weight.png"
)

fig.savefig(
    ruta_grafico,
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# ============================================================
# 10. GRAFICO DE TIPOS DE RESULTADOS
# ============================================================

fig, ax = plt.subplots(figsize=(9, 6))

resumen.plot(
    kind="bar",
    ax=ax,
)

ax.set_title("Distribucion de resultados del modelo Class Weight")
ax.set_xlabel("Tipo de resultado")
ax.set_ylabel("Cantidad de accidentes")
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

ruta_grafico_resumen = (
    RUTA_RESULTADOS / "G07_tipos_resultados_class_weight.png"
)

fig.savefig(
    ruta_grafico_resumen,
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# ============================================================
# 11. FINALIZACION
# ============================================================

print("\n7. ARCHIVOS GENERADOS")

print(
    RUTA_RESULTADOS / "G06_resultados_clasificacion.csv"
)

print(
    RUTA_RESULTADOS / "G06_registros_mal_clasificados.csv"
)

print(ruta_grafico)
print(ruta_grafico_resumen)

print("\nANALISIS DE ERRORES COMPLETADO.")
