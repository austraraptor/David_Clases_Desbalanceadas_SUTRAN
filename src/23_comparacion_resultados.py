
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# ============================================================
# 1. CONFIGURACION
# ============================================================

RAIZ = Path(__file__).resolve().parents[1]
RUTA_RESULTADOS = RAIZ / "resultados"

RUTA_CV = RUTA_RESULTADOS / "G02_validacion_cruzada.csv"
RUTA_TEST = RUTA_RESULTADOS / "G03_evaluacion_final.csv"

# ============================================================
# 2. CARGAR RESULTADOS
# ============================================================

print("=" * 70)
print("COMPARACION: VALIDACION CRUZADA Y EVALUACION FINAL")
print("=" * 70)

cv = pd.read_csv(RUTA_CV)
test = pd.read_csv(RUTA_TEST)

print("\n1. MODELOS EN VALIDACION CRUZADA")
print(cv["Modelo"].tolist())

print("\n2. MODELOS EN EVALUACION FINAL")
print(test["Modelo"].tolist())

# ============================================================
# 3. UNIR RESULTADOS
# ============================================================

comparacion = cv.merge(
    test,
    on="Modelo",
    how="inner",
    validate="one_to_one",
)

if len(comparacion) != 5:
    raise ValueError(
        "La comparacion no contiene los cinco modelos esperados."
    )

# ============================================================
# 4. COMPARACION DE METRICAS
# ============================================================

columnas = [
    "Modelo",
    "balanced_accuracy_media",
    "Balanced_Accuracy",
    "f1_media",
    "F1_Fatal",
    "recall_media",
    "Recall_Fatal",
    "precision_media",
    "Precision_Fatal",
]

tabla = comparacion[columnas].copy()

tabla = tabla.rename(
    columns={
        "balanced_accuracy_media": "BA_validacion",
        "Balanced_Accuracy": "BA_prueba",
        "f1_media": "F1_validacion",
        "F1_Fatal": "F1_prueba",
        "recall_media": "Recall_validacion",
        "Recall_Fatal": "Recall_prueba",
        "precision_media": "Precision_validacion",
        "Precision_Fatal": "Precision_prueba",
    }
)

print("\n" + "=" * 70)
print("3. COMPARACION DE METRICAS")
print("=" * 70)

print(
    tabla.to_string(
        index=False,
        float_format="%.4f",
    )
)

# ============================================================
# 5. DIFERENCIA ENTRE VALIDACION Y PRUEBA
# ============================================================

tabla["Diferencia_BA"] = (
    tabla["BA_prueba"] - tabla["BA_validacion"]
).abs()

tabla["Diferencia_F1"] = (
    tabla["F1_prueba"] - tabla["F1_validacion"]
).abs()

print("\n" + "=" * 70)
print("4. DIFERENCIAS ABSOLUTAS ENTRE VALIDACION Y PRUEBA")
print("=" * 70)

print(
    tabla[
        [
            "Modelo",
            "Diferencia_BA",
            "Diferencia_F1",
        ]
    ].to_string(
        index=False,
        float_format="%.4f",
    )
)

# ============================================================
# 6. GUARDAR TABLA
# ============================================================

ruta_tabla = (
    RUTA_RESULTADOS / "G04_comparacion_cv_prueba.csv"
)

tabla.to_csv(
    ruta_tabla,
    index=False,
    encoding="utf-8-sig",
)

# ============================================================
# 7. GRAFICO DE EXACTITUD BALANCEADA
# ============================================================

posiciones = range(len(tabla))
ancho = 0.36

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    [p - ancho / 2 for p in posiciones],
    tabla["BA_validacion"],
    ancho,
    label="Validacion cruzada",
)

ax.bar(
    [p + ancho / 2 for p in posiciones],
    tabla["BA_prueba"],
    ancho,
    label="Evaluacion final",
)

ax.set_title(
    "Comparacion de exactitud balanceada por modelo"
)

ax.set_xlabel("Modelo")
ax.set_ylabel("Exactitud balanceada")

ax.set_xticks(
    list(posiciones),
    tabla["Modelo"],
    rotation=15,
)

ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

ruta_grafico = (
    RUTA_RESULTADOS / "G04_comparacion_balanced_accuracy.png"
)

fig.savefig(
    ruta_grafico,
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# ============================================================
# 8. GRAFICO DE F1 PARA LA CLASE FATAL
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    [p - ancho / 2 for p in posiciones],
    tabla["F1_validacion"],
    ancho,
    label="Validacion cruzada",
)

ax.bar(
    [p + ancho / 2 for p in posiciones],
    tabla["F1_prueba"],
    ancho,
    label="Evaluacion final",
)

ax.set_title(
    "Comparacion del F1-score de la clase fatal"
)

ax.set_xlabel("Modelo")
ax.set_ylabel("F1-score fatal")

ax.set_xticks(
    list(posiciones),
    tabla["Modelo"],
    rotation=15,
)

ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

ruta_grafico_f1 = (
    RUTA_RESULTADOS / "G05_comparacion_f1_fatal.png"
)

fig.savefig(
    ruta_grafico_f1,
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# ============================================================
# 9. RESUMEN AUTOMATICO
# ============================================================

mejor_ba_cv = tabla.loc[
    tabla["BA_validacion"].idxmax()
]

mejor_ba_test = tabla.loc[
    tabla["BA_prueba"].idxmax()
]

mejor_f1_test = tabla.loc[
    tabla["F1_prueba"].idxmax()
]

mejor_recall_test = tabla.loc[
    tabla["Recall_prueba"].idxmax()
]

print("\n" + "=" * 70)
print("5. RESUMEN DE RESULTADOS")
print("=" * 70)

print(
    f"Mejor BA en validacion cruzada: "
    f"{mejor_ba_cv['Modelo']} "
    f"({mejor_ba_cv['BA_validacion']:.4f})"
)

print(
    f"Mejor BA en prueba: "
    f"{mejor_ba_test['Modelo']} "
    f"({mejor_ba_test['BA_prueba']:.4f})"
)

print(
    f"Mejor F1 fatal en prueba: "
    f"{mejor_f1_test['Modelo']} "
    f"({mejor_f1_test['F1_prueba']:.4f})"
)

print(
    f"Mayor Recall fatal en prueba: "
    f"{mejor_recall_test['Modelo']} "
    f"({mejor_recall_test['Recall_prueba']:.4f})"
)

print("\n6. ARCHIVOS GENERADOS")
print(ruta_tabla)
print(ruta_grafico)
print(ruta_grafico_f1)

print("\nCOMPARACION COMPLETADA CORRECTAMENTE.")
