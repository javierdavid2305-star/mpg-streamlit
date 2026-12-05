import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Consumo de combustible - mpg', page_icon='⛽')


@st.cache_resource
def cargar_modelo():
    return joblib.load('modelo_mpg.joblib')


modelo = cargar_modelo()

st.title('Predicción del consumo de combustible')
st.write('Dataset mpg (carros de 1970 a 1982) · Modelo: red neuronal (pipeline completo serializado)')

col1, col2 = st.columns(2)
with col1:
    weight = st.number_input('Peso del carro (libras)', min_value=1500, max_value=5500, value=3000, step=50)
    cylinders = st.selectbox('Cilindros', [3, 4, 5, 6, 8], index=1)
    acceleration = st.number_input('Aceleración (segundos de 0 a 60 mph)', min_value=8.0, max_value=25.0, value=15.5, step=0.5)
with col2:
    model_year = st.slider('Año del modelo (19xx)', min_value=70, max_value=82, value=76)
    origin = st.selectbox('Origen', ['usa', 'japan', 'europe'])

carro = pd.DataFrame([{'cylinders': cylinders, 'weight': weight, 'acceleration': acceleration,
                       'model_year': model_year, 'origin': origin}])

if st.button('Predecir', type='primary'):
    mpg = modelo.predict(carro)[0]
    st.success(f'Consumo estimado: {mpg:.1f} millas por galón ({mpg * 0.425144:.1f} km por litro).')
    st.caption('Error promedio del modelo en datos de prueba: alrededor de 2 millas por galón.')
    with st.expander('Datos enviados al modelo'):
        st.dataframe(carro)
