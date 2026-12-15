
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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
SEMILLA = 42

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
print("PASO 27: ANALISIS DE COEFICIENTES - REGRESION LOGISTICA")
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
# 4. ENTRENAR MODELO CLASS WEIGHT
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

print("Modelo entrenado correctamente.")

# ============================================================
# 5. EXTRAER COEFICIENTES
# ============================================================

print("\n3. EXTRACCION DE COEFICIENTES")

preprocesador_ajustado = modelo.named_steps[
    "preprocesamiento"
]

clasificador = modelo.named_steps["clasificador"]

nombres_variables = (
    preprocesador_ajustado.get_feature_names_out()
)

coeficientes = clasificador.coef_[0]

tabla_coeficientes = pd.DataFrame(
    {
        "Variable": nombres_variables,
        "Coeficiente": coeficientes,
        "Odds_Ratio": np.exp(
            np.clip(coeficientes, -20, 20)
        ),
    }
)

tabla_coeficientes["Direccion"] = np.where(
    tabla_coeficientes["Coeficiente"] > 0,
    "Positiva",
    "Negativa",
)

tabla_coeficientes["Magnitud"] = (
    tabla_coeficientes["Coeficiente"].abs()
)

tabla_coeficientes = tabla_coeficientes.sort_values(
    by="Magnitud",
    ascending=False,
).reset_index(drop=True)

tabla_coeficientes.to_csv(
    RUTA_RESULTADOS / "G12_coeficientes_modelo.csv",
    index=False,
    encoding="utf-8-sig",
)

# ============================================================
# 6. MOSTRAR COEFICIENTES
# ============================================================

print("\n4. COEFICIENTES CON MAYOR MAGNITUD")

print(
    tabla_coeficientes.head(20)[
        ["Variable", "Coeficiente", "Odds_Ratio", "Direccion"]
    ].to_string(
        index=False,
        float_format="%.5f",
    )
)

# ============================================================
# 7. COEFICIENTES POSITIVOS Y NEGATIVOS
# ============================================================

positivos = tabla_coeficientes.sort_values(
    by="Coeficiente",
    ascending=False,
).head(10)

negativos = tabla_coeficientes.sort_values(
    by="Coeficiente",
    ascending=True,
).head(10)

print("\n5. DIEZ COEFICIENTES MAS POSITIVOS")

print(
    positivos[
        ["Variable", "Coeficiente", "Odds_Ratio"]
    ].to_string(
        index=False,
        float_format="%.5f",
    )
)

print("\n6. DIEZ COEFICIENTES MAS NEGATIVOS")

print(
    negativos[
        ["Variable", "Coeficiente", "Odds_Ratio"]
    ].to_string(
        index=False,
        float_format="%.5f",
    )
)

# ============================================================
# 8. GRAFICO DE COEFICIENTES
# ============================================================

seleccion = pd.concat(
    [
        positivos,
        negativos,
    ]
).drop_duplicates(subset="Variable")

seleccion = seleccion.sort_values(
    by="Coeficiente",
    ascending=True,
)

fig, ax = plt.subplots(figsize=(11, 8))

ax.barh(
    seleccion["Variable"],
    seleccion["Coeficiente"],
)

ax.axvline(
    0,
    linestyle="--",
)

ax.set_title(
    "Coeficientes de la Regresion Logistica - Class Weight"
)

ax.set_xlabel("Valor del coeficiente")
ax.set_ylabel("Variables transformadas")

ax.grid(
    axis="x",
    alpha=0.25,
)

fig.tight_layout()

ruta_grafico = (
    RUTA_RESULTADOS / "G13_coeficientes_modelo.png"
)

fig.savefig(
    ruta_grafico,
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# ============================================================
# 9. INTERPRETACION GENERAL
# ============================================================

print("\n7. RESUMEN DEL MODELO")

print(f"Cantidad de coeficientes: {len(coeficientes)}")
print(f"Coeficientes positivos: {(coeficientes > 0).sum()}")
print(f"Coeficientes negativos: {(coeficientes < 0).sum()}")
print(f"Intercepto: {clasificador.intercept_[0]:.5f}")

print("\nVARIABLES NUMERICAS")

print(
    "Las variables numericas fueron estandarizadas. "
    "Sus coeficientes representan cambios por una desviacion "
    "estandar en la variable."
)

print("\nVARIABLES CATEGORICAS")

print(
    "Las variables categoricas fueron codificadas mediante "
    "OneHotEncoder. Sus coeficientes corresponden a las "
    "categorias codificadas y no deben interpretarse como "
    "comparaciones directas contra una categoria de referencia."
)

print(
    "\nIMPORTANTE: los coeficientes describen asociaciones "
    "del modelo y no demuestran causalidad."
)

# ============================================================
# 10. ARCHIVOS GENERADOS
# ============================================================

print("\n8. ARCHIVOS GENERADOS")

print(
    RUTA_RESULTADOS / "G12_coeficientes_modelo.csv"
)

print(ruta_grafico)

print("\nANALISIS DE COEFICIENTES COMPLETADO.")
