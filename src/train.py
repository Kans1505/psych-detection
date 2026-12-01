import os
import sys
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# src/ folder ko path mein daalo taaki preprocess import ho sake
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

df = pd.read_csv("data/dataset.csv").dropna(subset=["text", "label"])

# locked_split: dataset ke creators ka fixed split, leakage nahi
train = df[df["locked_split"] == "train"].copy()
val = df[df["locked_split"] == "validation"].copy()
test = df[df["locked_split"] == "test"].copy()

for part in (train, val, test):
    part["clean"] = part["text"].apply(clean_text)

# Vectorizer sirf train par fit hota hai (no leakage)
vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
Xtr = vec.fit_transform(train["clean"])

clf = LogisticRegression(max_iter=1000, class_weight="balanced")
clf.fit(Xtr, train["label"])

print("=== VALIDATION ===")
print(classification_report(val["label"], clf.predict(vec.transform(val["clean"]))))

pred = clf.predict(vec.transform(test["clean"]))
print("=== TEST ===")
print(classification_report(test["label"], pred))
print("Confusion matrix:")
print(confusion_matrix(test["label"], pred))

os.makedirs("models", exist_ok=True)
joblib.dump(vec, "models/vectorizer.joblib")
joblib.dump(clf, "models/logreg.joblib")
print("Model saved in models/")