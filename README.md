# Predicción de depresión en estudiantes universitarios

Trabajo final del Diplomado de Machine Learning en Python (Ruta Fundamentos), Facultad de Ciencias Exactas y Naturales, Universidad de Antioquia.

**Autor: Juan David Tapia**

## Qué y por qué

La depresión en estudiantes universitarios afecta su rendimiento académico, su permanencia en la universidad y su bienestar. Identificar a tiempo a los estudiantes en riesgo permitiría a las unidades de bienestar universitario priorizar acompañamiento.

**Pregunta:** ¿es posible predecir si un estudiante universitario presenta depresión a partir de variables sociodemográficas, académicas, de entorno social y socioeconómicas?

**Hipótesis:** un modelo de Machine Learning entrenado con estas variables identifica a los estudiantes con depresión mejor que una línea base que siempre predice la clase mayoritaria, medido con F1 y recall de la clase "depresión" en el conjunto de prueba.

## Datos

- **Fuente:** *Student Depression Dataset*, Kaggle. https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset (28.11.2026)
- **Contenido:** encuesta a 4.464 estudiantes universitarios de Bangladés, con 12 variables y la variable objetivo `Depression` (26,9% "Yes").
- El archivo original está en `datalake/raw/` y **no se modifica**. Toda la limpieza y transformación se hace en código (`src/datos.py`).

### Adaptación al contexto colombiano

| Variable original | Transformación |
|---|---|
| `Home_division` (8 divisiones de Bangladés) | `Socioeconomic_risk`: nivel de riesgo socioeconómico de 0 (bajo) a 3 (alto), según desarrollo económico e incidencia de pobreza de cada división |
| `CGPA` (escala 0–4) | Escala colombiana 0–5 (conversión lineal ×5/4) |

## Estructura del repositorio

```
├── app/
│   └── streamlit_app.py      app con formulario para estimar el riesgo
├── datalake/
│   ├── raw/                  datos originales (no se editan)
│   └── processed/            train.csv, val.csv, test.csv
├── models/                   modelo final (.joblib)
├── notebooks/
│   ├── 01_eda.ipynb          pregunta, hipótesis y análisis exploratorio
│   ├── 02_preparation.ipynb  transformaciones y división de los datos
│   ├── 03_training.ipynb     línea base, modelos e hiperparámetros
│   └── 04_evaluation.ipynb   evaluación en prueba y predicción de ejemplo
├── reports/
│   ├── figures/              figuras generadas por los notebooks
│   ├── interactivas/         gráficas interactivas (Plotly) en HTML
│   ├── eda-report.html       reporte automático (ydata-profiling)
│   ├── articulo_fuente.html  fuente del artículo (se imprime a PDF)
│   └── articulo.pdf          artículo final
├── src/
│   ├── datos.py              cargar, transformar y dividir los datos
│   └── modelo.py             preprocesador, pipeline y métricas
├── README.md
└── requirements.txt          librerías y versiones
```

## Cómo ejecutarlo

Requiere Python 3.12.

1. Clonar el repositorio y entrar a la carpeta:
   ```
   git clone <url-del-repositorio>
   cd entrega-final-diplomado-
   ```
2. Crear y activar un entorno virtual:
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   source .venv/bin/activate       # Linux / macOS
   ```
3. Instalar las dependencias:
   ```
   pip install -r requirements.txt
   ```
4. Ejecutar los notebooks **en orden** (01 → 04), desde la carpeta `notebooks/` y con el kernel del entorno `.venv`. Cada notebook usa los archivos que genera el anterior.

Todos los procesos aleatorios usan una semilla fija (`SEMILLA = 42` en `src/datos.py`), así que los resultados son reproducibles.

## App de Streamlit

Formulario para ingresar los datos de un estudiante y obtener la probabilidad estimada de depresión con el modelo final. Permite ajustar el umbral de decisión desde la barra lateral. Requiere haber ejecutado antes los notebooks, porque usa `models/modelo_final.joblib`.

Desde la raíz del repositorio, con el entorno activado:

```
streamlit run app/streamlit_app.py
```

> La app es un ejercicio académico de tamizaje y **no reemplaza un diagnóstico clínico**.

A continuación se muestra una imagen de referencia del formulario creado a travéz de la aplicación.

![Aplicación de tamizaje con Streamlit](/reports/figures/10_app.png)

## Gráficas interactivas

Se generan al ejecutar los notebooks y quedan en `reports/interactivas/`. GitHub no muestra las gráficas de Plotly dentro de los notebooks, así que hay que descargar los archivos HTML y abrirlos en el navegador:

| Archivo | Notebook | Qué muestra |
|---|---|---|
| `tasa_depresion_selector.html` | 01 | Tasa de depresión por categoría, con un menú para elegir la variable |
| `categorias_paralelas.html` | 01 | Combinaciones de situación sentimental, círculo de amigos y nivel socioeconómico frente a la depresión |
| `umbral_decision.html` | 04 | Deslizador del umbral de decisión: cómo cambian la matriz de confusión, la precisión, el recall y el F1 del modelo final |
