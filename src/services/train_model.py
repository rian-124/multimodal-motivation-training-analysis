import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

from src.services.feature_extraction import (
    extract_text_features,
    extract_audio_features,
    feature_fusion
)

from src.services.model_service import create_model, train_model
from src.services.evaluation_service import (
    evaluate_model,
    save_confusion_matrix,
    cross_validation
)

LABEL_MOTIVASI = {
    1: "Sangat Tidak Termotivasi",
    2: "Tidak Termotivasi",
    3: "Cukup Termotivasi",
    4: "Termotivasi",
    5: "Sangat Termotivasi"
}


def train_model_pipeline(dataset_path):

    print("=== TRAINING MODEL ===")

    data = pd.read_csv(dataset_path)

    # ======================
    # FEATURE EXTRACTION
    # ======================

    X_text, vectorizer = extract_text_features(data)

    X_audio = extract_audio_features(data)

    X = feature_fusion(X_text, X_audio)

    y = data["motivasi"]

    # ======================
    # TRAIN / TEST SPLIT
    # ======================

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ======================
    # MODEL TRAINING
    # ======================

    model = create_model()

    model = train_model(model, X_train, y_train)

    # ======================
    # CROSS VALIDATION
    # ======================

    scores = cross_validation(model, X_train, y_train)

    print(f"Cross-Validation Accuracy: {scores.mean() * 100:.2f}% (+/- {scores.std() * 100:.2f}%)")

    # ======================
    # EVALUATION (TEST SET)
    # ======================

    print("\n=== Evaluasi pada Test Set ===")

    report, cm = evaluate_model(model, X_test, y_test)

    print(report)

    save_confusion_matrix(cm)

    # ======================
    # OUTPUT PERSENTASE
    # ======================

    proba = model.predict_proba(X_test)
    classes = model.classes_

    print("\n=== HASIL PREDIKSI MOTIVASI (TEST SET) ===")
    for i, row in enumerate(proba):
        pred = classes[np.argmax(row)]
        print(f"\nData ke-{i+1}:")
        for skala, persen in zip(classes, row):
            label = LABEL_MOTIVASI.get(skala, f"Skala {skala}")
            print(f"  {label} ({skala}): {round(persen * 100, 2)}%")
        print(f"  Prediksi: {LABEL_MOTIVASI.get(pred, pred)} ({pred})")

    # ======================
    # SAVE MODEL
    # ======================

    os.makedirs("src/models", exist_ok=True)

    joblib.dump(model, "src/models/model.pkl")
    joblib.dump(vectorizer, "src/models/vectorizer.pkl")

    print("\nModel berhasil disimpan")