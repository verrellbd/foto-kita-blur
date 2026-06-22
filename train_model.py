"""Train a gesture classifier on the collected landmark data.

Usage:
    python train_model.py

Reads data.csv, trains a small scikit-learn pipeline (StandardScaler + SVM),
reports accuracy on a held-out test split, and saves the model to model.joblib.
"""

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

DATA_PATH = "data.csv"
MODEL_PATH = "model.joblib"


def main():
    df = pd.read_csv(DATA_PATH)
    if df.empty:
        raise RuntimeError("data.csv is empty. Run collect_data.py first.")

    print("Class balance:\n", df["label"].value_counts(), "\n")

    X = df.drop(columns=["label"]).values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # SVM with RBF kernel works well on these low-dim, normalized features.
    # probability=True lets the live app threshold on confidence.
    clf = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10, gamma="scale", probability=True),
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print("Test accuracy:", clf.score(X_test, y_test))
    print("\nClassification report:\n", classification_report(y_test, preds))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    print("Labels order:", clf.classes_)

    joblib.dump(clf, MODEL_PATH)
    print("\nSaved model to", MODEL_PATH)


if __name__ == "__main__":
    main()
