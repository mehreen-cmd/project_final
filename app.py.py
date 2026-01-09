import numpy as np
import joblib
import streamlit as st
import joblib

# Load trained model
MODEL_PATH = "movie_knn_model.pkl"  # Trained model path
model = joblib.load(MODEL_PATH)

# Streamlit App UI
st.title("🎬 ML-Based Movie Recommendation System")

user_id = st.text_input("Enter User ID (e.g., 196)")
movie_id = st.text_input("Enter Movie ID (e.g., 302)")

if st.button("Predict Rating"):
    if user_id and movie_id:
        prediction = model.predict(str(user_id), str(movie_id))
        st.success(f"Predicted Rating: {round(prediction.est,2)}")
    else:
        st.error("Please enter both User ID and Movie ID")
