import streamlit as st
import joblib
import re
import string

# ---------- Page Config ----------
st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# ---------- Custom CSS ----------
st.markdown("""
    <style>
        body {
            background-color: #0f1117;
            color: white;
        }
        .title {
            font-size: 40px;
            font-weight: bold;
            color: #f5c518;
            text-align: center;
        }
        .subtitle {
            text-align: center;
            font-size: 18px;
            color: #aaaaaa;
        }
    </style>
""", unsafe_allow_html=True)

# ---------- Title ----------
st.markdown('<div class="title">Fake News Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Logistic Regression + TF-IDF</div>', unsafe_allow_html=True)
st.write("")

# ---------- Text Cleaning ----------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text.strip()

# ---------- Load Model (CACHED) ----------
@st.cache_resource
def load_model():
    model = joblib.load("fake_news_model.joblib")
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    return model, vectorizer

model, vectorizer = load_model()

# ---------- Input ----------
news_text = st.text_area(
    "Enter News Article Text",
    height=200,
    placeholder="Paste the news content here..."
)

# ---------- Predict ----------
if st.button("Check Authenticity"):
    if news_text.strip() == "":
        st.warning("Please enter some news text.")
    else:
        cleaned_text = clean_text(news_text)
        vector = vectorizer.transform([cleaned_text])
        prediction = model.predict(vector)[0]

        if prediction == 1:
            st.success("✅ This looks like REAL news")
        else:
            st.error("🚨 This looks like FAKE news")

# ---------- Footer ----------
st.markdown("---")
st.markdown("Built using Logistic Regression & TF-IDF | Fast Optimized Model")
