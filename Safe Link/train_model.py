import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Loading dataset...")

df = pd.read_csv("C:\\Users\\adity\\OneDrive\\Desktop\\tejas\\FINAL DON\\FINAL DON\\phishing.csv")

df.columns = df.columns.str.strip()

print("Dataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))

if "class" not in df.columns:
    raise Exception("class column not found in dataset")

df = df.replace(["?", "NA", "N/A", ""], np.nan)

for column in df.columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna()

X = df.drop("class", axis=1)

if "Index" in X.columns:
    X = X.drop("Index", axis=1)

y = df["class"]

def convert_class(value):
    if value == -1:
        return 1
    if value == 1:
        return 0
    return value

y = y.apply(convert_class)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print()
print("Model Accuracy:", round(accuracy * 100, 2), "%")
print()
print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

model_data = {
    "model": model,
    "features": list(X.columns)
}

import os

joblib.dump(model_data, "model.pkl")

print("model.pkl created successfully")
print("File location:", os.path.abspath("model.pkl"))
print("File exists:", os.path.exists("model.pkl"))