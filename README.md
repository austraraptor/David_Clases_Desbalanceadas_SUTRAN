# Clases desbalanceadas: accidentes de tránsito en carreteras del Perú

## 1. Descripción del proyecto

Proyecto académico individual del tema **Clases desbalanceadas**, desarrollado en Python utilizando Positron, para estudiar y comparar técnicas de aprendizaje automático frente al desequilibrio de clases en los registros de accidentes de tránsito en carreteras del Perú.

El objetivo es evaluar cómo distintas estrategias de balanceo afectan la clasificación de accidentes con y sin fallecidos, prestando especial atención a la identificación de la clase minoritaria.

**Título del proyecto:**

Comparación de técnicas de aprendizaje automático para el tratamiento de clases desbalanceadas en la clasificación de accidentes de tránsito fatales en carreteras del Perú.

## 2. Fuente de datos

- **Entidad:** Superintendencia de Transporte Terrestre de Personas, Carga y Mercancías (SUTRAN).
- **Plataforma:** Plataforma Nacional de Datos Abiertos del Perú.
- **Periodo de los registros:** 2020–2021.
- **Cobertura:** carreteras nacionales y departamentales del Perú.
- **Formato:** CSV.
- **Licencia indicada en la ficha oficial:** Open Data Commons Attribution License (ODC-By).

**Fuente oficial:**

https://www.datosabiertos.gob.pe/dataset/accidentes-de-tr%C3%A1nsito-en-carreteras

El archivo original utilizado se encuentra en:

`data/original/accidentes_sutran.csv`

Se reconoce a SUTRAN y a la Plataforma Nacional de Datos Abiertos del Perú como fuentes de los datos.

## 3. Preparación de los datos

El archivo original contiene 8 155 registros y 9 columnas.

Durante la preparación de los datos:

- Se identificaron y eliminaron 35 registros duplicados exactos.
- Se excluyeron 3 registros sin información válida sobre fallecidos.
- Se construyó la variable objetivo `CLASE_FATAL`.
- Se conservaron 8 117 registros para el análisis.
- Se identificaron 7 166 accidentes sin fallecidos (clase 0).
- Se identificaron 951 accidentes con fallecidos (clase 1).

**Distribución de clases:**

| Clase | Descripción | Registros | Porcentaje |
|---|---|---:|---:|
| 0 | Accidentes sin fallecidos | 7 166 | 88.28 % |
| 1 | Accidentes con fallecidos | 951 | 11.72 % |
| **Total** | | **8 117** | **100 %** |

La variable objetivo se definió de la siguiente manera:

- **0:** `FALLECIDOS = 0`.
- **1:** `FALLECIDOS > 0`.

Se excluyeron `FALLECIDOS`, `HERIDOS` y `FECHA_CORTE` de las variables predictoras. La variable `HERIDOS` se excluyó porque representa otra consecuencia del accidente y podría introducir información posterior al evento. `FECHA_CORTE` se excluyó por tratarse de información de corte del registro.

También se realizaron procedimientos de limpieza, tratamiento de valores faltantes, transformación de variables temporales y codificación de variables categóricas.

## 4. Técnicas comparadas

Se evaluaron cinco enfoques de clasificación mediante regresión logística:

1. **Modelo base:** regresión logística sin balanceo.
2. **Class Weight:** regresión logística con ponderación de clases.
3. **Random Under-Sampling:** submuestreo aleatorio de la clase mayoritaria.
4. **Random Over-Sampling:** sobremuestreo aleatorio de la clase minoritaria.
5. **SMOTENC:** sobremuestreo sintético para conjuntos de datos con variables numéricas y categóricas.

Las técnicas de remuestreo se aplicaron dentro de los procesos de entrenamiento para evitar utilizar información del conjunto de prueba durante el balanceo.

## 5. Evaluación

Se utilizaron las siguientes métricas y procedimientos:

- Exactitud (Accuracy).
- Exactitud balanceada (Balanced Accuracy).
- Precisión de la clase fatal (Precision).
- Sensibilidad de la clase fatal (Recall).
- F1-score de la clase fatal.
- Average Precision (AP).
- Matrices de confusión.
- Validación cruzada estratificada de 5 particiones.
- Análisis de errores de clasificación.
- Evaluación de diferentes umbrales de decisión.
- Importancia de variables mediante permutación.
- Análisis de coeficientes del modelo.
- Análisis de estabilidad mediante validación cruzada repetida.

La división de los datos se realizó de manera estratificada, utilizando:

- **80 %:** conjunto de entrenamiento.
- **20 %:** conjunto de prueba.
- **Semilla aleatoria:** 42.

El conjunto de prueba contiene 1 624 registros, de los cuales 190 corresponden a accidentes con fallecidos.

## 6. Resultados principales

Los siguientes resultados corresponden a la evaluación sobre el conjunto de prueba, utilizando el umbral de clasificación de 0.50.

| Modelo | Balanced Accuracy | Recall fatal | F1 fatal |
|---|---:|---:|---:|
| Modelo base | 0.5232 | 0.0526 | 0.0957 |
| Class Weight | **0.6206** | 0.5579 | **0.2827** |
| Under-Sampling | 0.6136 | **0.5737** | 0.2739 |
| Over-Sampling | 0.6063 | 0.5368 | 0.2695 |
| SMOTENC | 0.5936 | 0.5053 | 0.2588 |

**Interpretación de los resultados:**

- El modelo base obtuvo una exactitud convencional elevada, pero presentó un recall de apenas 0.0526 para la clase fatal, por lo que identificó muy pocos accidentes con fallecidos.
- Class Weight obtuvo la mayor exactitud balanceada (0.6206) y el mayor F1-score de la clase fatal (0.2827).
- Under-Sampling alcanzó el mayor recall de la clase fatal (0.5737), identificando una mayor proporción de accidentes fatales.
- Over-Sampling y SMOTENC también mejoraron la identificación de la clase minoritaria respecto al modelo base.

Por tanto, **Class Weight se seleccionó como modelo principal**, considerando su desempeño en exactitud balanceada y F1-score. Under-Sampling representa una alternativa cuando se prioriza el recall de la clase fatal.

La selección del modelo se realizó después de comparar los resultados de validación cruzada y prueba. Por ello, la prueba no constituye una evaluación final completamente independiente de la selección del modelo; esta situación se reconoce como una limitación metodológica.

## 7. Estructura del proyecto

```text
David_Clases_Desbalanceadas_SUTRAN/
│
├── data/
│   ├── original/
│   │   └── accidentes_sutran.csv
│   │
│   └── procesado/
│
├── documentos/
│   └── conclusiones_generales.txt
│
├── resultados/
│   ├── G01_distribucion_clases.png
│   ├── G02_validacion_cruzada.csv
│   ├── G03_evaluacion_final.csv
│   ├── G03_matrices_confusion.png
│   ├── G04_comparacion_cv_prueba.csv
│   ├── G05_comparacion_f1_fatal.png
│   ├── G10_importancia_variables.csv
│   ├── G14_estabilidad_cv_resumen.csv
│   ├── G15_estabilidad_modelo.png
│   ├── G16_consolidacion_modelos.csv
│   ├── G17_comparacion_consolidada.csv
│   ├── G18_estabilidad_consolidada.csv
│   ├── G19_importancia_consolidada.csv
│   ├── G20_comparacion_general_modelos.png
│   ├── G21_top_importancia_variables.png
│   ├── G22_resumen_general.csv
│   └── otros resultados y gráficos
│
├── src/
│   ├── 01_exploracion_inicial.py
│   ├── 02_limpieza_datos.py
│   ├── 03_analisis_variables.py
│   ├── ...
│   └── 29_consolidacion_resultados.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

Los archivos procesados se generan mediante los scripts y no necesitan estar incluidos en el repositorio.

## 8. Requisitos

El proyecto fue desarrollado utilizando las siguientes versiones:

| Herramienta o biblioteca | Versión |
|---|---|
| Python | 3.13.14 |
| pandas | 2.3.3 |
| numpy | 2.4.6 |
| matplotlib | 3.11.1 |
| seaborn | 0.13.2 |
| scikit-learn | 1.9.0 |
| imbalanced-learn | 0.14.2 |
| openpyxl | 3.1.5 |

**Entorno de desarrollo:** Positron.

## 9. Instalación y reproducción

Para reproducir el proyecto, se deben seguir los siguientes pasos desde una terminal de Windows PowerShell.

### 9.1. Clonar el repositorio

```powershell
git clone https://github.com/austraraptor/David_Clases_Desbalanceadas_SUTRAN.git
```

Ingresar a la carpeta del proyecto:

```powershell
cd David_Clases_Desbalanceadas_SUTRAN
```

### 9.2. Crear un entorno virtual

```powershell
python -m venv .venv
```

### 9.3. Activar el entorno virtual

```powershell
.\.venv\Scripts\Activate.ps1
```

### 9.4. Instalar las dependencias

```powershell
python -m pip install -r requirements.txt
```

### 9.5. Ejecutar los scripts

El archivo original de SUTRAN ya se encuentra incluido en:

`data/original/accidentes_sutran.csv`

Desde la carpeta raíz del proyecto, ejecutar los 29 scripts en orden numérico:

```powershell
1..29 | ForEach-Object {
    $script = Get-ChildItem src -Filter "$($_.ToString('00'))_*.py"

    if (-not $script) {
        throw "No se encontró el script número $_"
    }

    Write-Host "Ejecutando $($script.Name)"

    python $script.FullName

    if ($LASTEXITCODE -ne 0) {
        throw "Error al ejecutar $($script.Name)"
    }
}
```

Los scripts generan los archivos procesados, métricas, tablas y gráficos dentro de las carpetas correspondientes.

## 10. Limitaciones

- Los registros corresponden al periodo 2020–2021 y no representan necesariamente las condiciones actuales.
- La clasificación es retrospectiva: identifica si un accidente registrado tuvo fallecidos según las características disponibles en los registros.
- Los resultados no constituyen una predicción del riesgo antes de que ocurra un accidente.
- La importancia de variables y los coeficientes representan asociaciones del modelo, no relaciones causales.
- La selección del modelo se realizó considerando resultados de validación cruzada y prueba, por lo que la evaluación sobre prueba no es completamente independiente del proceso de selección.
- El modelo no debe utilizarse como sistema operativo de decisión sin validación externa, revisión de calidad de datos y evaluación adicional.

## 11. Autoría

**Estudiante:** David Leon Callohuanca Condori

**Curso:** Ciencia de Datos I

**Semana:** 4

**Tema asignado:** Clases desbalanceadas

**Herramientas:** Python y Positron.

**Repositorio público de GitHub:**

https://github.com/austraraptor/David_Clases_Desbalanceadas_SUTRAN

**Tipo de trabajo:** Proyecto académico individual.

