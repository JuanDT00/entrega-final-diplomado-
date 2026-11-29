"""App de Streamlit: estimación del riesgo de depresión de un estudiante.

Ejecutar desde la raíz del repositorio:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.append(str(RAIZ))

import joblib
import pandas as pd
import streamlit as st

from src.datos import cargar_datos, preparar_datos
from src.modelo import predecir_riesgo

RUTA_MODELO = RAIZ / 'models' / 'modelo_final.joblib'
RUTA_METRICAS = RAIZ / 'reports' / 'metricas_prueba.csv'

# Etiquetas en español -> valores con los que se entrenó el modelo
GENERO = {'Femenino': 'Female', 'Masculino': 'Male'}
SITUACION_SENTIMENTAL = {
    'Soltero(a)': 'Single',
    'En una relación': 'In a Relationship',
    'Relación complicada': 'Complicated',
}
ESTADO_CIVIL = {'No casado(a)': 'Unmarried', 'Casado(a)': 'Married', 'Separado(a)': 'Separated'}
CONVIVENCIA = {'Con su familia': 'Family', 'Sin su familia (solo o con otros estudiantes)': 'Bachelor'}
CIRCULO_AMIGOS = {'Sí': 'Yes', 'No': 'No'}
NIVEL_FAMILIAR = {
    'Medio-bajo': 'Lower Middle class',
    'Medio': 'Middle class',
    'Alto': 'Rich class',
}
RIESGO_SOCIOECONOMICO = {
    'Bajo (región con alto desarrollo económico)': 0,
    'Medio-bajo': 1,
    'Medio-alto': 2,
    'Alto (región con mayor pobreza y vulnerabilidad)': 3,
}


@st.cache_resource
def cargar_modelo():
    return joblib.load(RUTA_MODELO)


@st.cache_data
def cargar_referencia():
    """Datos de entrenamiento transformados, para dar contexto al resultado."""
    return preparar_datos(cargar_datos())


st.set_page_config(page_title='Riesgo de depresión en estudiantes', page_icon='🎓', layout='wide')

if not RUTA_MODELO.exists():
    st.error('No se encontró `models/modelo_final.joblib`. Ejecuta primero los notebooks 01 a 04.')
    st.stop()

modelo = cargar_modelo()
referencia = cargar_referencia()

# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.header('Configuración')
    umbral = st.slider(
        'Umbral de decisión', min_value=0.10, max_value=0.80, value=0.50, step=0.05,
        help='Si la probabilidad estimada es igual o mayor al umbral, el estudiante se marca '
             'como "en riesgo". Un umbral más bajo detecta más casos, pero genera más falsas alarmas.',
    )
    st.caption(
        'Con 0,50 el modelo detectó el 68% de los casos en el conjunto de prueba. '
        'Con 0,30 detectó el 96%, a cambio del doble de falsas alarmas.'
    )

    st.header('Sobre el modelo')
    st.markdown(
        f'**{type(modelo[-1]).__name__}** entrenado con una encuesta a 4.464 estudiantes '
        'universitarios de Bangladés, adaptada al contexto colombiano. No usa la variable '
        '`Health_condition`.'
    )
    if RUTA_METRICAS.exists():
        metricas = pd.read_csv(RUTA_METRICAS, index_col='modelo')
        if 'Sin Health_condition' in metricas.index:
            m = metricas.loc['Sin Health_condition']
            st.markdown('**Desempeño en el conjunto de prueba** (umbral 0,5):')
            c1, c2 = st.columns(2)
            c1.metric('Recall', f'{m["recall"]:.2f}')
            c2.metric('Precisión', f'{m["precision"]:.2f}')
            c1.metric('F1', f'{m["f1"]:.2f}')
            c2.metric('ROC-AUC', f'{m["roc_auc"]:.2f}')

# ------------------------------------------------------------------ contenido principal
st.title('🎓 Estimación del riesgo de depresión en estudiantes universitarios')
st.warning(
    '**Esta herramienta no es un diagnóstico clínico.** Es un modelo académico de tamizaje con '
    'desempeño moderado (de cada 10 estudiantes que marca, unos 4 tienen depresión). '
    'Si tú o alguien cercano necesita apoyo, acude a bienestar universitario o a un profesional de salud mental.'
)

with st.form('formulario'):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader('Datos personales')
        genero = st.selectbox('Género', list(GENERO))
        edad = st.slider('Edad', 17, 28, 21)
        situacion = st.selectbox('Situación sentimental', list(SITUACION_SENTIMENTAL))
        estado_civil = st.selectbox('Estado civil', list(ESTADO_CIVIL))

    with col2:
        st.subheader('Datos académicos')
        semestre = st.slider('Semestre actual', 0, 13, 5, help='0 = aún no ha iniciado el primer semestre.')
        promedio = st.slider('Promedio acumulado (escala 0 a 5)', 2.8, 5.0, 4.0, step=0.1,
                             help='El rango está limitado a los valores con los que se entrenó el modelo (2,8 a 5,0).')
        convivencia = st.selectbox('¿Con quién vive?', list(CONVIVENCIA))

    with col3:
        st.subheader('Entorno social y socioeconómico')
        amigos = st.radio('¿Tiene un círculo de amigos?', list(CIRCULO_AMIGOS), horizontal=True)
        nivel_familiar = st.selectbox('Nivel socioeconómico familiar', list(NIVEL_FAMILIAR), index=1)
        riesgo = st.selectbox('Riesgo socioeconómico de su región de origen', list(RIESGO_SOCIOECONOMICO))
        costo = st.number_input(
            'Costo de vida semestral (USD) sin incluir estudios', min_value=0, max_value=32000, value=9500, step=500,
            help='En la unidad del dataset original, que no está documentada. Rango de entrenamiento: 0 a 32.000; mediana: 9.500.',
        )

    enviado = st.form_submit_button('Estimar riesgo', type='primary', width='stretch')

if enviado:
    estudiante = pd.DataFrame([{
        'Gender': GENERO[genero],
        'Age': edad,
        'Family_background': NIVEL_FAMILIAR[nivel_familiar],
        'Relationship_status': SITUACION_SENTIMENTAL[situacion],
        'Marital_status': ESTADO_CIVIL[estado_civil],
        'Living_style': CONVIVENCIA[convivencia],
        'Current_semester': semestre,
        'CGPA': promedio,
        'friend_circle': CIRCULO_AMIGOS[amigos],
        'Cost_without_study': costo,
        'Socioeconomic_risk': RIESGO_SOCIOECONOMICO[riesgo],
    }])

    resultado = predecir_riesgo(modelo, estudiante, umbral=umbral).iloc[0]
    probabilidad = float(resultado['probabilidad_depresion'])
    en_riesgo = resultado['prediccion'] == 'Sí'

    st.divider()
    st.subheader('Resultado')
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric('Probabilidad estimada de depresión', f'{probabilidad:.0%}')
        st.progress(probabilidad)
        st.caption(f'Umbral de decisión: {umbral:.2f}'.replace('.', ','))
    with c2:
        if en_riesgo:
            st.error(
                f'**Perfil en riesgo.** La probabilidad estimada ({probabilidad:.0%}) es igual o mayor al '
                f'umbral ({umbral:.0%}). Se recomendaría ofrecerle acompañamiento de bienestar universitario.'
            )
        else:
            st.success(
                f'**Perfil sin riesgo destacado.** La probabilidad estimada ({probabilidad:.0%}) es menor al '
                f'umbral ({umbral:.0%}).'
            )

        # Contexto: estudiantes del dataset con la misma situación sentimental y círculo de amigos
        grupo = referencia[
            (referencia['Relationship_status'] == SITUACION_SENTIMENTAL[situacion])
            & (referencia['friend_circle'] == CIRCULO_AMIGOS[amigos])
        ]
        tasa_grupo = (grupo['Depression'] == 'Yes').mean()
        tasa_global = (referencia['Depression'] == 'Yes').mean()
        n_grupo = f'{len(grupo):,}'.replace(',', '.')  # separador de miles en español
        st.info(
            f'**Contexto:** en los datos de entrenamiento, el {tasa_grupo:.0%} de los {n_grupo} estudiantes '
            f'con situación sentimental "{situacion.lower()}" y '
            f'{"con" if amigos == "Sí" else "sin"} círculo de amigos tenía depresión '
            f'(promedio general: {tasa_global:.0%}). La situación sentimental es la variable más influyente del modelo.'
        )
