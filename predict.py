import os
import sys
import numpy as np
import joblib


from src.preprocessing.preprocess_text import clean_text
from src.preprocessing.extract_audio import extract_mfcc


MODEL_PATH = "src/models/model.pkl"
VECTORIZER_PATH = "src/models/vectorizer.pkl"


def predict_motivasi(text, audio_path):

    if not os.path.exists(audio_path):
        raise Exception("File audio tidak ditemukan")

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    # ======================
    # TEXT FEATURE
    # ======================

    text_clean = clean_text(text)

    X_text = vectorizer.transform([text_clean]).toarray()

    # ======================
    # AUDIO FEATURE
    # ======================

    mfcc = extract_mfcc(audio_path)

    X_audio = np.array(mfcc).reshape(1, -1)

    # ======================
    # FEATURE FUSION
    # ======================

    X = np.hstack((X_text, X_audio))

    # ======================
    # PREDIKSI
    # ======================

    pred = model.predict(X)[0]

    prob = model.predict_proba(X)[0]

    return pred, prob


if __name__ == "__main__":

    text = input("Masukkan cerita pengalaman belajar:\n")

    audio = input("Masukkan path audio (.wav):\n")

    pred, prob = predict_motivasi(text, audio)

    print("\n=== HASIL ANALISIS MOTIVASI ===")

    for i, p in enumerate(prob):
        print(f"Motivasi {i+1} : {round(p*100,2)}%")

    print("\nPrediksi Akhir :", pred)