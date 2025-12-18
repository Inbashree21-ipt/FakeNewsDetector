import streamlit as st
import pickle

# Load model and vectorizer
with open("fake_news_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# App title
st.set_page_config(page_title="Fake News Detector")
st.title("📰 Fake News Detection App")
st.write("Enter a news article text to check whether it is **Fake** or **Real**.")

# Text input
news_text = st.text_area("Enter News Text Here")

# Prediction button
if st.button("Predict"):
    if news_text.strip() == "":
        st.warning("⚠️ Please enter some text.")
    else:
        transformed_text = vectorizer.transform([news_text])
        prediction = model.predict(transformed_text)

        if prediction[0] == 1:
            st.success("✅ This news is **REAL**")
        else:
            st.error("🚨 This news is **FAKE**")
