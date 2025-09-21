import numpy as np
import streamlit as st
import pandas as pd
import joblib

# Cargar modelo entrenado
modelo = joblib.load("modelo_gasolina.py")

# Cargar dataset para obtener lista de estados
df = pd.read_csv("gasolina_limpia.csv")
estados = sorted(df["estado"].unique())

# Interfaz
st.title("📊 Estimador del precio de gasolina")

estado = st.selectbox("Selecciona un estado:", estados)
mes = st.slider("Selecciona un mes:", 1, 12, 6)
año = st.slider("Selecciona un año:", int(df["año"].min()), int(df["año"].max()), 2023)

# Convertir estado a código
estado_cod = df[df["estado"] == estado]["estado_cod"].iloc[0]

# Predicción
if st.button("Predecir precio"):
    prediccion = modelo.predict([[estado_cod, mes, año]])
    st.metric("Precio estimado de gasolina", f"${prediccion[0]:.2f} MXN")

