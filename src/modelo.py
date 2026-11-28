"""Preprocesamiento, entrenamiento y evaluación de modelos."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

BINARIAS = ['Gender', 'Living_style', 'friend_circle']
NOMINALES = ['Relationship_status', 'Marital_status']
ORDEN_ORDINALES = {
    'Family_background': ['Lower Middle class', 'Middle class', 'Rich class'],
    'Health_condition': ['Critical', 'Abnormal', 'Normal', 'Good'],
}
NUMERICAS = ['Age', 'Current_semester', 'CGPA', 'Cost_without_study', 'Socioeconomic_risk']


def construir_preprocesador(columnas, escalar=True):
    """Crea el ColumnTransformer para las columnas presentes en ``columnas``.

    Si se excluye una variable de X (por ejemplo ``Health_condition``),
    el preprocesador se ajusta solo. Con ``escalar=False`` las numéricas
    pasan sin cambios (útil para modelos de árboles).
    """
    columnas = list(columnas)
    conocidas = set(BINARIAS) | set(NOMINALES) | set(ORDEN_ORDINALES) | set(NUMERICAS)
    desconocidas = set(columnas) - conocidas
    if desconocidas:
        raise ValueError(f'Columnas sin tipo asignado: {desconocidas}')

    binarias = [c for c in BINARIAS if c in columnas]
    nominales = [c for c in NOMINALES if c in columnas]
    ordinales = [c for c in ORDEN_ORDINALES if c in columnas]
    numericas = [c for c in NUMERICAS if c in columnas]

    return ColumnTransformer(
        transformers=[
            ('bin', OneHotEncoder(drop='if_binary', sparse_output=False), binarias),
            ('nom', OneHotEncoder(handle_unknown='ignore', sparse_output=False), nominales),
            ('ord', OrdinalEncoder(categories=[ORDEN_ORDINALES[c] for c in ordinales]), ordinales),
            ('num', StandardScaler() if escalar else 'passthrough', numericas),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform='pandas')


def construir_pipeline(modelo, columnas, escalar=True):
    """Une preprocesador y modelo en un solo Pipeline de scikit-learn."""
    return Pipeline([
        ('preprocesador', construir_preprocesador(columnas, escalar=escalar)),
        ('modelo', modelo),
    ])


# Métricas para cross_validate / búsqueda de hiperparámetros (nombres de scikit-learn)
METRICAS_CV = {
    'accuracy': 'accuracy',
    'balanced_accuracy': 'balanced_accuracy',
    'precision': 'precision',
    'recall': 'recall',
    'f1': 'f1',
    'roc_auc': 'roc_auc',
    'pr_auc': 'average_precision',
}


def _puntajes(modelo, X):
    """Probabilidad (o puntaje) de la clase positiva, para ROC-AUC y PR-AUC."""
    if hasattr(modelo, 'predict_proba'):
        return modelo.predict_proba(X)[:, 1]
    if hasattr(modelo, 'decision_function'):
        return modelo.decision_function(X)
    return None


def evaluar_clasificador(modelo, X, y, nombre='modelo'):
    """Calcula las métricas de clasificación binaria y las devuelve en un dict."""
    y_pred = modelo.predict(X)
    metricas = {
        'modelo': nombre,
        'accuracy': accuracy_score(y, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y, y_pred),
        'precision': precision_score(y, y_pred, zero_division=0),
        'recall': recall_score(y, y_pred, zero_division=0),
        'f1': f1_score(y, y_pred, zero_division=0),
    }
    puntajes = _puntajes(modelo, X)
    if puntajes is not None:
        metricas['roc_auc'] = roc_auc_score(y, puntajes)
        metricas['pr_auc'] = average_precision_score(y, puntajes)
    return metricas


def predecir_riesgo(modelo, X, umbral=0.5):
    """Devuelve la probabilidad de depresión y la clase predicha para cada fila de X.

    ``X`` debe tener las mismas columnas con las que se entrenó el modelo
    (ya transformadas: ``Socioeconomic_risk`` y ``CGPA`` en escala 0-5).
    """
    columnas = list(modelo.feature_names_in_)
    faltantes = set(columnas) - set(X.columns)
    if faltantes:
        raise ValueError(f'Faltan columnas para predecir: {faltantes}')

    probabilidad = modelo.predict_proba(X[columnas])[:, 1]
    return pd.DataFrame({
        'probabilidad_depresion': probabilidad.round(3),
        'prediccion': ['Sí' if p >= umbral else 'No' for p in probabilidad],
    }, index=X.index)


def tabla_metricas(resultados):
    """Convierte una lista de dicts de ``evaluar_clasificador`` en DataFrame."""
    return pd.DataFrame(resultados).set_index('modelo').round(3)
