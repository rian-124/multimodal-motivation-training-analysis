import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing.preprocess_text import clean_text
from src.preprocessing.extract_audio import extract_mfcc, extract_audio_features_full, AUDIO_FEATURES_SIZE


def extract_text_features(data):

    texts = data["text"].apply(clean_text)

    vectorizer = TfidfVectorizer(max_features=100)

    X_text = vectorizer.fit_transform(texts).toarray()

    return X_text, vectorizer


def extract_audio_features(data):

    audio_features = []

    for audio in data["audio"]:

        if pd.isna(audio):
            audio_features.append(np.zeros(AUDIO_FEATURES_SIZE))
            continue

        path = os.path.join("src/dataset/audio_wav", audio)

        if not os.path.exists(path):
            audio_features.append(np.zeros(AUDIO_FEATURES_SIZE))
            continue

        features = extract_audio_features_full(path)

        if features is None:
            audio_features.append(np.zeros(AUDIO_FEATURES_SIZE))
        else:
            audio_features.append(features)

    return np.array(audio_features)


def feature_fusion(X_text, X_audio):

    return np.hstack((X_text, X_audio))