
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title='Fraud Detection Demo', layout='centered')
st.title('💳 Fraud Detection Demo')
st.write('Load a sample row to predict fraud probability (demo app).')
st.warning('Note: This is a demo. Train and export a model to use here.')
uploaded = st.file_uploader('Upload CSV with same schema', type='csv')
if uploaded:
    df = pd.read_csv(uploaded)
    st.write(df.head())
    st.info('You can wire this to a trained pipeline using joblib.load(...)')
