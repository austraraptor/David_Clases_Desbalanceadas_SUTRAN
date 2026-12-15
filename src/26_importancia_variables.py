
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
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

SEMILLA = 42

# ============================================================
# 2. CARGAR DATOS
# ============================================================

print("=" * 70)
print("PASO 26: IMPORTANCIA DE LAS VARIABLES PREDICTORAS")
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

print("\n2. ENTRENAMIENTO DEL MODELO")

modelo.fit(X_train, y_train)

print("Modelo Class Weight entrenado correctamente.")

# ============================================================
# 5. RENDIMIENTO ORIGINAL
# ============================================================

rendimiento_original = modelo.score(X_test, y_test)

from sklearn.metrics import balanced_accuracy_score

predicciones = modelo.predict(X_test)

rendimiento_original = balanced_accuracy_score(
    y_test,
    predicciones,
)

print("\n3. RENDIMIENTO ORIGINAL")
print(
    "Balanced Accuracy: "
    f"{rendimiento_original:.4f}"
)

# ============================================================
# 6. IMPORTANCIA POR PERMUTACION
# ============================================================

print("\n4. CALCULO DE IMPORTANCIA POR PERMUTACION")

importancia = permutation_importance(
    modelo,
    X_test,
    y_test,
    scoring="balanced_accuracy",
    n_repeats=20,
    random_state=SEMILLA,
    n_jobs=-1,
)

tabla_importancia = pd.DataFrame(
    {
        "Variable": X_test.columns,
        "Importancia_media": importancia.importances_mean,
        "Desviacion_estandar": importancia.importances_std,
    }
)

tabla_importancia = tabla_importancia.sort_values(
    by="Importancia_media",
    ascending=False,
).reset_index(drop=True)

tabla_importancia.to_csv(
    RUTA_RESULTADOS / "G10_importancia_variables.csv",
    index=False,
    encoding="utf-8-sig",
)

# ============================================================
# 7. MOSTRAR RESULTADOS
# ============================================================

print("\n5. IMPORTANCIA DE LAS VARIABLES")

print(
    tabla_importancia.to_string(
        index=False,
        float_format="%.5f",
    )
)

print("\n6. CINCO VARIABLES MAS IMPORTANTES")

print(
    tabla_importancia.head(5).to_string(
        index=False,
        float_format="%.5f",
    )
)

# ============================================================
# 8. GRAFICO DE IMPORTANCIA
# ============================================================

tabla_grafico = tabla_importancia.head(15).sort_values(
    by="Importancia_media",
    ascending=True,
)

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    tabla_grafico["Variable"],
    tabla_grafico["Importancia_media"],
    xerr=tabla_grafico["Desviacion_estandar"],
    capsize=3,
)

ax.axvline(
    0,
    linestyle="--",
)

ax.set_title(
    "Importancia de las variables - Modelo Class Weight"
)

ax.set_xlabel(
    "Disminucion de Balanced Accuracy al permutar"
)

ax.set_ylabel("Variables predictoras")

ax.grid(
    axis="x",
    alpha=0.25,
)

fig.tight_layout()

ruta_grafico = (
    RUTA_RESULTADOS / "G11_importancia_variables.png"
)

fig.savefig(
    ruta_grafico,
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# ============================================================
# 9. INTERPRETACION AUTOMATICA
# ============================================================

print("\n7. INTERPRETACION")

positivas = tabla_importancia[
    tabla_importancia["Importancia_media"] > 0
]

negativas = tabla_importancia[
    tabla_importancia["Importancia_media"] < 0
]

print(
    "Variables cuya permutacion reduce el rendimiento: "
    f"{len(positivas)}"
)

print(
    "Variables cuya permutacion no reduce el rendimiento: "
    f"{len(negativas)}"
)

if not tabla_importancia.empty:
    primera = tabla_importancia.iloc[0]

    print(
        "Variable con mayor importancia: "
        f"{primera['Variable']}"
    )

    print(
        "Importancia media: "
        f"{primera['Importancia_media']:.5f}"
    )

print("\n8. ARCHIVOS GENERADOS")

print(
    RUTA_RESULTADOS / "G10_importancia_variables.csv"
)

print(ruta_grafico)

print("\nANALISIS DE IMPORTANCIA COMPLETADO.")
