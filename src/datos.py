"""Carga, limpieza y transformación de los datos de depresión en estudiantes.

Los datos crudos de ``datalake/raw/`` nunca se modifican: todas las
transformaciones se hacen en memoria con las funciones de este módulo.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEMILLA = 42

RAIZ = Path(__file__).resolve().parents[1]
RUTA_RAW = RAIZ / 'datalake' / 'raw' / 'Student_Depression_Dataset.csv'
RUTA_PROCESSED = RAIZ / 'datalake' / 'processed'

OBJETIVO = 'Depression'

# Nivel de riesgo socioeconómico por división de Bangladés (0 = Bajo ... 3 = Alto).
# Basado en desarrollo económico, infraestructura e incidencia de pobreza
# (encuesta HIES y Mapa de Pobreza del Banco Mundial / BBS).
RIESGO_POR_DIVISION = {
    'Dhaka': 0, 'Chittagong': 0,                 # Riesgo bajo
    'Sylhet': 1, 'Khulna': 1,                    # Riesgo medio-bajo
    'Rajshahi': 2,                               # Riesgo medio-alto
    'Mymensingh': 3, 'Barisal': 3, 'Rangpur': 3, # Riesgo alto
}

ESCALA_CGPA_ORIGEN = 4.0   # Bangladés
ESCALA_CGPA_DESTINO = 5.0  # Colombia


def cargar_datos(ruta=RUTA_RAW):
    """Lee el CSV crudo y lo devuelve como DataFrame."""
    return pd.read_csv(ruta, sep=',')


def transformar_division(df):
    """Reemplaza ``Home_division`` por ``Socioeconomic_risk`` (0 a 3)."""
    df = df.copy()
    riesgo = df['Home_division'].map(RIESGO_POR_DIVISION)

    sin_mapear = df.loc[riesgo.isna(), 'Home_division'].unique()
    if len(sin_mapear) > 0:
        raise ValueError(f'Divisiones sin mapear: {sin_mapear}')

    df['Socioeconomic_risk'] = riesgo.astype(int)
    return df.drop(columns='Home_division')


def transformar_cgpa(df):
    """Convierte ``CGPA`` de la escala 0-4 a la escala colombiana 0-5."""
    df = df.copy()
    if not df['CGPA'].between(0, ESCALA_CGPA_ORIGEN).all():
        raise ValueError('Hay valores de CGPA fuera del rango 0-4')

    df['CGPA'] = (df['CGPA'] * ESCALA_CGPA_DESTINO / ESCALA_CGPA_ORIGEN).round(1)
    return df


def preparar_datos(df):
    """Aplica todas las transformaciones de dominio (división y CGPA).

    Sirve tanto para el conjunto completo como para datos nuevos al predecir.
    """
    return transformar_cgpa(transformar_division(df))


def separar_objetivo(df):
    """Devuelve ``X`` y ``y`` con la variable objetivo codificada (No=0, Yes=1)."""
    X = df.drop(columns=OBJETIVO)
    y = df[OBJETIVO].map({'No': 0, 'Yes': 1})
    return X, y


def dividir_datos(X, y, tam_train=0.7, semilla=SEMILLA):
    """Divide en entrenamiento, validación y prueba de forma estratificada.

    Con ``tam_train=0.7`` queda 70% / 15% / 15%.
    """
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, train_size=tam_train, stratify=y, random_state=semilla
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, train_size=0.5, stratify=y_temp, random_state=semilla
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def guardar_conjuntos(conjuntos, ruta=RUTA_PROCESSED):
    """Guarda cada par (X, y) como CSV. ``conjuntos`` es {'train': (X, y), ...}."""
    ruta = Path(ruta)
    ruta.mkdir(parents=True, exist_ok=True)
    for nombre, (X, y) in conjuntos.items():
        X.assign(**{OBJETIVO: y}).to_csv(ruta / f'{nombre}.csv', index=False)


def cargar_conjunto(nombre, ruta=RUTA_PROCESSED):
    """Lee un conjunto guardado (``'train'``, ``'val'`` o ``'test'``) y devuelve X, y."""
    df = pd.read_csv(Path(ruta) / f'{nombre}.csv')
    return df.drop(columns=OBJETIVO), df[OBJETIVO]
