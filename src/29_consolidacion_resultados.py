
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ============================================================
# PASO 29: CONSOLIDACION DE RESULTADOS Y CONCLUSIONES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTADOS_DIR = BASE_DIR / "resultados"
DOCUMENTOS_DIR = BASE_DIR / "documentos"

DOCUMENTOS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("PASO 29: CONSOLIDACION DE RESULTADOS Y CONCLUSIONES")
print("=" * 70)


# ============================================================
# 1. CARGA DE RESULTADOS
# ============================================================

archivos = {
    "evaluacion": RESULTADOS_DIR / "G03_evaluacion_final.csv",
    "comparacion": RESULTADOS_DIR / "G04_comparacion_cv_prueba.csv",
    "estabilidad": RESULTADOS_DIR / "G14_estabilidad_cv_resumen.csv",
    "importancia": RESULTADOS_DIR / "G10_importancia_variables.csv",
}

for nombre, ruta in archivos.items():
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontro el archivo requerido: {ruta}"
        )

evaluacion = pd.read_csv(archivos["evaluacion"])
comparacion = pd.read_csv(archivos["comparacion"])
estabilidad = pd.read_csv(archivos["estabilidad"])
importancia = pd.read_csv(archivos["importancia"])

print("\n1. ARCHIVOS CARGADOS")
for nombre, ruta in archivos.items():
    print(f"{nombre}: {ruta.name}")


# ============================================================
# 2. COMPARACION DE LOS CINCO MODELOS
# ============================================================

print("\n2. EVALUACION FINAL DE LOS MODELOS")

columnas_modelos = [
    "Modelo",
    "Accuracy",
    "Balanced_Accuracy",
    "Precision_Fatal",
    "Recall_Fatal",
    "F1_Fatal",
]

if not set(columnas_modelos).issubset(evaluacion.columns):
    raise ValueError(
        "Las columnas de G03_evaluacion_final.csv no coinciden."
    )

evaluacion = evaluacion[columnas_modelos].copy()
evaluacion = evaluacion.sort_values(
    "Balanced_Accuracy",
    ascending=False,
)

print(evaluacion.to_string(index=False))

evaluacion.to_csv(
    RESULTADOS_DIR / "G16_consolidacion_modelos.csv",
    index=False,
)


# ============================================================
# 3. COMPARACION ENTRE VALIDACION Y PRUEBA
# ============================================================

print("\n3. COMPARACION ENTRE VALIDACION CRUZADA Y PRUEBA")

columnas_comparacion = [
    "Modelo",
    "BA_validacion",
    "BA_prueba",
    "F1_validacion",
    "F1_prueba",
    "Recall_validacion",
    "Recall_prueba",
    "Precision_validacion",
    "Precision_prueba",
    "Diferencia_BA",
    "Diferencia_F1",
]

if not set(columnas_comparacion).issubset(comparacion.columns):
    raise ValueError(
        "Las columnas de G04_comparacion_cv_prueba.csv no coinciden."
    )

comparacion = comparacion[columnas_comparacion].copy()
print(comparacion.to_string(index=False))

comparacion.to_csv(
    RESULTADOS_DIR / "G17_comparacion_consolidada.csv",
    index=False,
)


# ============================================================
# 4. ESTABILIDAD DEL MODELO CLASS WEIGHT
# ============================================================

print("\n4. ESTABILIDAD DEL MODELO CLASS WEIGHT")

metricas_estabilidad = [
    "Balanced_Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Average_Precision",
]

if not {"Metrica", "Media", "Desviacion_estandar"}.issubset(
    estabilidad.columns
):
    raise ValueError(
        "Las columnas de G14_estabilidad_cv_resumen.csv no coinciden."
    )

estabilidad_seleccionada = estabilidad[
    estabilidad["Metrica"].isin(metricas_estabilidad)
].copy()

print(estabilidad_seleccionada.to_string(index=False))

estabilidad_seleccionada.to_csv(
    RESULTADOS_DIR / "G18_estabilidad_consolidada.csv",
    index=False,
)


# ============================================================
# 5. IMPORTANCIA DE LAS VARIABLES
# ============================================================

print("\n5. IMPORTANCIA DE LAS VARIABLES")

if not {
    "Variable",
    "Importancia_media",
    "Desviacion_estandar",
}.issubset(importancia.columns):
    raise ValueError(
        "Las columnas de G10_importancia_variables.csv no coinciden."
    )

importancia = importancia.sort_values(
    "Importancia_media",
    ascending=False,
).copy()

print(importancia.head(10).to_string(index=False))

importancia.to_csv(
    RESULTADOS_DIR / "G19_importancia_consolidada.csv",
    index=False,
)


# ============================================================
# 6. IDENTIFICACION DE LOS MEJORES RESULTADOS
# ============================================================

mejor_ba = evaluacion.loc[
    evaluacion["Balanced_Accuracy"].idxmax()
]

mejor_f1 = evaluacion.loc[
    evaluacion["F1_Fatal"].idxmax()
]

mejor_recall = evaluacion.loc[
    evaluacion["Recall_Fatal"].idxmax()
]

mejor_ba_cv = comparacion.loc[
    comparacion["BA_validacion"].idxmax()
]

mejor_ba_prueba = comparacion.loc[
    comparacion["BA_prueba"].idxmax()
]

mejor_variable = importancia.iloc[0]

print("\n6. MEJORES RESULTADOS")

print(
    f"Mejor Balanced Accuracy en prueba: "
    f"{mejor_ba['Modelo']} "
    f"({mejor_ba['Balanced_Accuracy']:.4f})"
)

print(
    f"Mejor F1 de clase fatal: "
    f"{mejor_f1['Modelo']} "
    f"({mejor_f1['F1_Fatal']:.4f})"
)

print(
    f"Mayor Recall de clase fatal: "
    f"{mejor_recall['Modelo']} "
    f"({mejor_recall['Recall_Fatal']:.4f})"
)

print(
    f"Mejor Balanced Accuracy en validacion: "
    f"{mejor_ba_cv['Modelo']} "
    f"({mejor_ba_cv['BA_validacion']:.4f})"
)

print(
    f"Mejor Balanced Accuracy en prueba: "
    f"{mejor_ba_prueba['Modelo']} "
    f"({mejor_ba_prueba['BA_prueba']:.4f})"
)

print(
    f"Variable de mayor importancia: "
    f"{mejor_variable['Variable']} "
    f"({mejor_variable['Importancia_media']:.4f})"
)


# ============================================================
# 7. GRAFICO COMPARATIVO DE MODELOS
# ============================================================

metricas_grafico = evaluacion.melt(
    id_vars="Modelo",
    value_vars=[
        "Balanced_Accuracy",
        "Recall_Fatal",
        "F1_Fatal",
    ],
    var_name="Metrica",
    value_name="Valor",
)

plt.figure(figsize=(12, 7))

sns.barplot(
    data=metricas_grafico,
    x="Modelo",
    y="Valor",
    hue="Metrica",
)

plt.title(
    "Comparacion de modelos para clasificar accidentes fatales"
)
plt.xlabel("Modelo")
plt.ylabel("Valor de la metrica")
plt.ylim(0, 1)
plt.xticks(rotation=20, ha="right")
plt.legend(title="Metrica")
plt.tight_layout()

plt.savefig(
    RESULTADOS_DIR / "G20_comparacion_general_modelos.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# 8. GRAFICO DE IMPORTANCIA DE VARIABLES
# ============================================================

top_importancia = importancia.head(10).sort_values(
    "Importancia_media",
    ascending=True,
)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=top_importancia,
    x="Importancia_media",
    y="Variable",
)

plt.title("Diez variables con mayor importancia")
plt.xlabel("Importancia media por permutacion")
plt.ylabel("Variable")
plt.tight_layout()

plt.savefig(
    RESULTADOS_DIR / "G21_top_importancia_variables.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# 9. CONCLUSIONES GENERALES
# ============================================================

conclusiones = [
    (
        "Se analizaron cinco alternativas de regresion logistica "
        "para abordar el desbalance de clases."
    ),
    (
        f"El modelo con mejor Balanced Accuracy en prueba fue "
        f"{mejor_ba['Modelo']}, con un valor de "
        f"{mejor_ba['Balanced_Accuracy']:.4f}."
    ),
    (
        f"El mayor Recall de la clase fatal correspondio a "
        f"{mejor_recall['Modelo']}, con "
        f"{mejor_recall['Recall_Fatal']:.4f}."
    ),
    (
        f"El modelo con mejor F1 para la clase fatal fue "
        f"{mejor_f1['Modelo']}, con "
        f"{mejor_f1['F1_Fatal']:.4f}."
    ),
    (
        f"En validacion cruzada, el mejor resultado de Balanced "
        f"Accuracy correspondio a {mejor_ba_cv['Modelo']}."
    ),
    (
        f"La variable con mayor importancia por permutacion fue "
        f"{mejor_variable['Variable']}."
    ),
    (
        "La importancia de las variables representa una contribucion "
        "predictiva y no demuestra relaciones causales."
    ),
    (
        "El estudio clasifica retrospectivamente accidentes registrados; "
        "no constituye un sistema de prediccion anticipada de accidentes."
    ),
    (
        "Los resultados no deben utilizarse como sistema operativo de "
        "decision sin validacion externa y evaluacion adicional."
    ),
]

print("\n7. CONCLUSIONES")

for numero, conclusion in enumerate(conclusiones, start=1):
    print(f"{numero}. {conclusion}")

ruta_conclusiones = DOCUMENTOS_DIR / "conclusiones_generales.txt"

ruta_conclusiones.write_text(
    "\n".join(
        f"{numero}. {conclusion}"
        for numero, conclusion in enumerate(conclusiones, start=1)
    ),
    encoding="utf-8",
)


# ============================================================
# 10. RESUMEN FINAL
# ============================================================

resumen = pd.DataFrame(
    [
        {
            "Criterio": "Mejor Balanced Accuracy en prueba",
            "Modelo": mejor_ba["Modelo"],
            "Valor": mejor_ba["Balanced_Accuracy"],
        },
        {
            "Criterio": "Mayor Recall fatal en prueba",
            "Modelo": mejor_recall["Modelo"],
            "Valor": mejor_recall["Recall_Fatal"],
        },
        {
            "Criterio": "Mejor F1 fatal en prueba",
            "Modelo": mejor_f1["Modelo"],
            "Valor": mejor_f1["F1_Fatal"],
        },
        {
            "Criterio": "Mejor Balanced Accuracy en validacion",
            "Modelo": mejor_ba_cv["Modelo"],
            "Valor": mejor_ba_cv["BA_validacion"],
        },
        {
            "Criterio": "Variable mas importante",
            "Modelo": mejor_variable["Variable"],
            "Valor": mejor_variable["Importancia_media"],
        },
    ]
)

resumen.to_csv(
    RESULTADOS_DIR / "G22_resumen_general.csv",
    index=False,
)

print("\n8. ARCHIVOS GENERADOS")

archivos_generados = [
    RESULTADOS_DIR / "G16_consolidacion_modelos.csv",
    RESULTADOS_DIR / "G17_comparacion_consolidada.csv",
    RESULTADOS_DIR / "G18_estabilidad_consolidada.csv",
    RESULTADOS_DIR / "G19_importancia_consolidada.csv",
    RESULTADOS_DIR / "G20_comparacion_general_modelos.png",
    RESULTADOS_DIR / "G21_top_importancia_variables.png",
    RESULTADOS_DIR / "G22_resumen_general.csv",
    ruta_conclusiones,
]

for ruta in archivos_generados:
    print(ruta)

print("\nCONSOLIDACION DE RESULTADOS COMPLETADA.")

