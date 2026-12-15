# Clases desbalanceadas: accidentes de tránsito en carreteras del Perú

## 1. Descripción del proyecto

Proyecto académico individual del tema **Clases desbalanceadas**, desarrollado en Python para estudiar y comparar técnicas de aprendizaje automático frente al desequilibrio de clases en los registros de accidentes de tránsito en carreteras del Perú.

El objetivo es evaluar cómo distintas estrategias de balanceo afectan la clasificación de accidentes con y sin fallecidos.

**Título:**

Comparación de técnicas de aprendizaje automático para el tratamiento de clases desbalanceadas en la clasificación de accidentes de tránsito fatales en carreteras del Perú.

## 2. Fuente de datos

- Entidad: Superintendencia de Transporte Terrestre de Personas, Carga y Mercancías (SUTRAN).
- Plataforma: Plataforma Nacional de Datos Abiertos del Perú.
- Periodo de los registros: 2020–2021.
- Cobertura: carreteras nacionales y departamentales del Perú.
- Formato: CSV.
- Licencia indicada en la ficha oficial: Open Data Commons Attribution License (ODC-By).

Fuente oficial:
https://www.datosabiertos.gob.pe/dataset/accidentes-de-tr%C3%A1nsito-en-carreteras

El archivo original utilizado se encuentra en:

data/original/accidentes_sutran.csv

Se reconoce a SUTRAN y a la Plataforma Nacional de Datos Abiertos del Perú como fuentes de los datos.

## 3. Preparación de los datos

El archivo original contiene 8 155 registros y 9 columnas.

Durante la preparación:
- Se identificaron y eliminaron 35 registros duplicados exactos.
- Se excluyeron 3 registros sin información válida sobre fallecidos.
- Se construyó la variable objetivo CLASE_FATAL.
- Se conservaron 8 117 registros para el análisis.
- Se identificaron 7 166 accidentes sin fallecidos (clase 0).
- Se identificaron 951 accidentes con fallecidos (clase 1).

Distribución de clases:
- Clase 0: 88.28 %.
- Clase 1: 11.72 %.

La variable objetivo se define así:
- 0: FALLECIDOS = 0.
- 1: FALLECIDOS > 0.

Se excluyeron FALLECIDOS, HERIDOS y FECHA_CORTE de las variables predictoras. HERIDOS se excluyó porque representa otra consecuencia del accidente y podría introducir información posterior al evento.

## 4. Técnicas comparadas

Se evaluaron cinco enfoques:

1. Regresión logística sin balanceo (modelo base).
2. Regresión logística con ponderación de clases (class_weight).
3. Submuestreo aleatorio (Random Under-Sampling).
4. Sobremuestreo aleatorio (Random Over-Sampling).
5. Sobremuestreo sintético para variables categóricas (SMOTENC).

Las técnicas de remuestreo se aplicaron dentro de los procesos de entrenamiento para evitar utilizar información del conjunto de prueba durante el balanceo.

## 5. Evaluación

Se utilizaron:
- Exactitud (Accuracy).
- Exactitud balanceada (Balanced Accuracy).
- Precisión de la clase fatal.
- Recall de la clase fatal.
- F1-score de la clase fatal.
- Average Precision (AP).
- Matrices de confusión.
- Validación cruzada estratificada.
- Análisis de estabilidad y de importancia por permutación.

La división de entrenamiento y prueba fue estratificada, con 80 % para entrenamiento y 20 % para prueba.

## 6. Resultados principales

En el conjunto de prueba:

| Modelo | Balanced Accuracy | Recall fatal | F1 fatal |
|---|---:|---:|---:|
| Modelo base | 0.5232 | 0.0526 | 0.0957 |
| Class Weight | 0.6206 | 0.5579 | 0.2827 |
| Under-Sampling | 0.6136 | 0.5737 | 0.2739 |
| Over-Sampling | 0.6063 | 0.5368 | 0.2695 |
| SMOTENC | 0.5936 | 0.5053 | 0.2588 |

Class Weight obtuvo la mayor exactitud balanceada y el mayor F1 de la clase fatal en la prueba. Under-Sampling alcanzó el mayor recall de la clase fatal.

La selección del modelo se realizó después de comparar los resultados de validación cruzada y prueba. Por ello, la prueba no constituye una evaluación final completamente independiente de la selección del modelo; esta situación se reconoce como limitación metodológica.

## 7. Estructura del proyecto

```text
David_Clases_Desbalanceadas_SUTRAN/
├── data/
│   ├── original/
│   │   └── accidentes_sutran.csv
│   └── procesado/
├── documentos/
│   └── conclusiones_generales.txt
├── resultados/
│   ├── G01_distribucion_clases.png
│   ├── G02_validacion_cruzada.csv
│   ├── G03_evaluacion_final.csv
│   ├── G04_comparacion_cv_prueba.csv
│   ├── G10_importancia_variables.csv
│   ├── G14_estabilidad_cv_resumen.csv
│   └── otros resultados y gráficos
├── src/
│   ├── 01_exploracion_inicial.py
│   ├── 02_limpieza_datos.py
│   ├── ...
│   └── 29_consolidacion_resultados.py
├── .gitignore
└── requirements.txt
```

## 8. Requisitos

- Python 3.13.14
- pandas 2.3.3
- numpy 2.4.6
- matplotlib 3.11.1
- seaborn 0.13.2
- scikit-learn 1.9.0
- imbalanced-learn 0.14.2
- openpyxl 3.1.5

## 9. Instalación y reproducción

Clonar el repositorio:

```bash
git clone URL_DEL_REPOSITORIO
cd David_Clases_Desbalanceadas_SUTRAN
```

Crear un entorno virtual:

```bash
python -m venv .venv
```

Activar en Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Instalar dependencias:

```bash
python -m pip install -r requirements.txt
```

Colocar el archivo original de SUTRAN en:

```text
data/original/accidentes_sutran.csv
```

Ejecutar los scripts en orden numérico desde la carpeta raíz:

```powershell
1..29 | ForEach-Object {
    $archivo = "src/{0:D2}_" -f $_
    $script = Get-ChildItem src -Filter "$($_.ToString('00'))_*.py"
    if (-not $script) {
        throw "No se encontró el script $archivo"
    }
    Write-Host "Ejecutando $($script.Name)"
    python $script.FullName
    if ($LASTEXITCODE -ne 0) {
        throw "Error al ejecutar $($script.Name)"
    }
}
```

Los scripts generan los archivos procesados, métricas y gráficos dentro de las carpetas correspondientes.

## 10. Limitaciones

- Los registros corresponden al periodo 2020–2021 y no representan necesariamente las condiciones actuales.
- La clasificación es retrospectiva: identifica si un accidente registrado tuvo fallecidos según sus características disponibles.
- Los resultados no constituyen una predicción del riesgo antes de que ocurra un accidente.
- La importancia de variables y los coeficientes representan asociaciones del modelo, no relaciones causales.
- El modelo no debe utilizarse como sistema operativo de decisión sin validación externa, revisión de calidad de datos y evaluación adicional.

## 11. Autoría

Proyecto académico individual desarrollado para el tema Clases desbalanceadas, utilizando Python y Positron.
