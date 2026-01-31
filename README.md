AI Fake News Detector
📌 Project Overview

Fake news spreads rapidly through online news portals and social media, making it difficult for students to identify trustworthy information.
This project presents an AI-based Fake News Detector that classifies news articles as Fake or Real using Natural Language Processing and Machine Learning techniques.

The system is designed to be simple, fast, explainable, and suitable for academic evaluation.

🎯 Objectives

Detect fake and real news articles based on text content

Apply NLP preprocessing and feature extraction

Train a Logistic Regression classifier

Provide predictions through a user-friendly Streamlit GUI

Ensure fast model loading and response time

🧠 Why Logistic Regression?

Efficient for large text datasets
Performs well with TF-IDF features
Easy to explain during viva or presentations
Common baseline model in NLP classification tasks

📂 Dataset Used

Fake and Real News Dataset (Kaggle)

Files:
Fake.csv → Fake news articles
True.csv → Real news articles

Columns:
title
text
subject
date
Labels:

Fake → 0
Real → 1

⚙️ Technologies Used

Python
Pandas, NumPy
Scikit-learn
NLTK
TF-IDF Vectorizer
Logistic Regression
Streamlit (GUI)
Joblib (Model Saving)

🧪 Machine Learning Pipeline

Data loading and labeling
Text cleaning (lowercase, remove URLs, punctuation, numbers)
Feature extraction using TF-IDF
Train-test split
Model training using Logistic Regression
Model evaluation (Accuracy, Confusion Matrix, Classification Report)
Model saving using Joblib
GUI integration using Streamlit

📊 Model Performance

Achieves high accuracy (~90%)
Balanced precision and recall for both classes
Fast prediction time due to lightweight model

🖥️ Streamlit GUI Features

Clean and modern interface
Text area for news input
One-click prediction
Clear Fake / Real output
Lightweight and fast loading