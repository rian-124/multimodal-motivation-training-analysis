import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from src.services.feature_extraction import (
    extract_text_features,
    extract_audio_features,
    feature_fusion
)
from src.services.model_service import create_model, train_model
from src.utils.constants import DATASET_AUGMENTED_PATH


def compare():

    data = pd.read_csv(DATASET_AUGMENTED_PATH)

    # Feature extraction
    X_text, vectorizer = extract_text_features(data)
    X_audio = extract_audio_features(data)
    X_multimodal = feature_fusion(X_text, X_audio)

    y = data["motivasi"]

    # Train/test split (sama untuk semua model)
    split_params = dict(test_size=0.2, random_state=42)

    scenarios = {
        "Teks Saja": X_text,
        "Audio Saja": X_audio,
        "Multimodal (Teks + Audio)": X_multimodal
    }

    print("=" * 65)
    print("PERBANDINGAN MODEL: TEKS vs AUDIO vs MULTIMODAL")
    print("=" * 65)

    results = []

    for name, X in scenarios.items():
        X_train, X_test, y_train, y_test = train_test_split(X, y, **split_params)

        model = create_model()
        model = train_model(model, X_train, y_train)

        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        report = classification_report(y_test, y_pred, output_dict=True)
        f1_macro = report["macro avg"]["f1-score"]
        f1_weighted = report["weighted avg"]["f1-score"]

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "F1 Macro": f1_macro,
            "F1 Weighted": f1_weighted
        })

        print(f"\n{'=' * 65}")
        print(f"Model: {name}")
        print(f"{'=' * 65}")
        print(f"Accuracy     : {accuracy * 100:.2f}%")
        print(f"F1 Macro     : {f1_macro * 100:.2f}%")
        print(f"F1 Weighted  : {f1_weighted * 100:.2f}%")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred))

    # Tabel ringkasan
    print("\n" + "=" * 65)
    print("RINGKASAN PERBANDINGAN")
    print("=" * 65)
    print(f"{'Model':<30} {'Accuracy':>10} {'F1 Macro':>10} {'F1 Weighted':>12}")
    print("-" * 65)

    for r in results:
        print(f"{r['Model']:<30} {r['Accuracy']*100:>9.2f}% {r['F1 Macro']*100:>9.2f}% {r['F1 Weighted']*100:>11.2f}%")

    # Kesimpulan
    best = max(results, key=lambda x: x["Accuracy"])
    print(f"\nModel terbaik: {best['Model']} (Accuracy: {best['Accuracy']*100:.2f}%)")


if __name__ == "__main__":
    compare()
