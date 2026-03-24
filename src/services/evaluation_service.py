import os
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt


def cross_validation(model, X, y):

    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = cross_val_score(model, X, y, cv=kfold)

    return scores


def evaluate_model(model, X, y):

    y_pred = model.predict(X)

    report = classification_report(y, y_pred)

    cm = confusion_matrix(y, y_pred)

    return report, cm

def save_confusion_matrix(cm):

    os.makedirs("src/models", exist_ok=True)

    plt.figure()

    plt.imshow(cm)

    plt.title("Confusion Matrix")

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.colorbar()

    plt.savefig("src/models/confusion_matrix.png")