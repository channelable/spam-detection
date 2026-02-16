import streamlit as st
import pickle

# Load model & vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("📩 Spam Message Classifier")

user_input = st.text_area("Enter a message:")

if st.button("Predict"):
    transformed = vectorizer.transform([user_input])
    prediction = model.predict(transformed)[0]
    if prediction == 1:
        st.error("🚨 Spam!")
    else:
        st.success("✅ Not Spam")
