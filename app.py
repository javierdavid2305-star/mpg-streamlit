import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Consumo de combustible - mpg', page_icon='⛽')


@st.cache_resource
def cargar():
    return (joblib.load('encoder.joblib'), joblib.load('imputer.joblib'),
            joblib.load('scaler.joblib'), joblib.load('modelo_mpg.joblib'))


encoder, imputer, scaler, modelo = cargar()


def predecir(carros):
    numericas = carros[['weight', 'cylinders', 'acceleration']].to_numpy(dtype=float)
    origen = encoder.transform(carros[['origin']])
    datos = imputer.transform(np.hstack([numericas, origen]))
    datos[:, :3] = scaler.transform(datos[:, :3])
    return modelo.predict(datos)


st.title('Predicción del consumo de combustible')
st.write('Dataset mpg · Modelo: red neuronal · Variables: peso, cilindros, aceleración y origen')

col1, col2 = st.columns(2)
with col1:
    weight = st.number_input('Peso del carro (libras)', min_value=1500, max_value=5500, value=3000, step=50)
    cylinders = st.selectbox('Cilindros', [3, 4, 5, 6, 8], index=1)
with col2:
    acceleration = st.number_input('Aceleración (segundos de 0 a 60 mph)', min_value=8.0, max_value=25.0, value=15.5, step=0.5)
    origin = st.selectbox('Origen', ['usa', 'japan', 'europe'])

carro = pd.DataFrame([{'cylinders': cylinders, 'weight': weight, 'acceleration': acceleration, 'origin': origin}])

if st.button('Predecir', type='primary'):
    mpg = predecir(carro)[0]
    st.success(f'Consumo estimado: {mpg:.1f} millas por galón ({mpg * 0.425144:.1f} km por litro).')
    st.caption('Error promedio del modelo en datos de prueba: alrededor de 3 millas por galón.')
    with st.expander('Datos enviados al modelo'):
        st.dataframe(carro)
