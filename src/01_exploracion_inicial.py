
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_CSV = (
    RUTA_BASE
    / "data"
    / "procesado"
    / "accidentes_sutran_preparado.csv"
)
RUTA_RESULTADOS = RUTA_BASE / "resultados"
RUTA_RESULTADOS.mkdir(exist_ok=True)

# Cargar base preparada
df = pd.read_csv(
    RUTA_CSV,
    encoding="utf-8-sig",
    sep=";"
)

# Distribucion correcta de clases
conteo = (
    df["CLASE_FATAL"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

etiquetas = ["No fatal", "Fatal"]
valores = conteo.tolist()

# Crear grafico
sns.set_theme(style="whitegrid")
plt.figure(figsize=(9, 6))

ax = sns.barplot(
    x=etiquetas,
    y=valores
)

plt.title(
    "Distribución de accidentes según presencia de fallecidos"
)
plt.xlabel("Clase del accidente")
plt.ylabel("Número de accidentes")

for i, valor in enumerate(valores):
    ax.text(
        i,
        valor + 80,
        f"{valor:,}",
        ha="center",
        fontsize=11
    )

plt.ylim(0, max(valores) * 1.15)
plt.tight_layout()

plt.savefig(
    RUTA_RESULTADOS / "G01_distribucion_clases.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("GRAFICO ACTUALIZADO CORRECTAMENTE")
print("\nDISTRIBUCION:")
print(conteo.rename(index={0: "No fatal", 1: "Fatal"}))

print("\nPORCENTAJES:")
print(
    (conteo / len(df) * 100)
    .round(2)
    .rename(index={0: "No fatal", 1: "Fatal"})
)

