# app.py
import streamlit as st
import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

# Charger modèle et vectorizer (à sauvegarder d'abord)
# joblib.dump(model, 'model.pkl')
# joblib.dump(vectorizer, 'vectorizer.pkl')

model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

def get_kmers(seq, k=3):
    return ' '.join([seq[i:i+k] for i in range(len(seq)-k+1)])

st.title("🔍 Prédicteur d'amyloïdogénicité des chaînes légères")
seq = st.text_input("Collez une séquence protéique (acides aminés)")

if seq:
    kmers = get_kmers(seq)
    X = vectorizer.transform([kmers])
    proba = model.predict_proba(X)[0,1]
    pred = "Amyloïdogène" if model.predict(X)[0] == 1 else "Non-amyloïdogène"
    
    st.write(f"**Prédiction :** {pred}")
    st.write(f"**Probabilité :** {proba:.3f}")
    st.progress(proba)