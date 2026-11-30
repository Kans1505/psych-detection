import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("data/dataset.csv").dropna(subset=["text", "label"])

train = df[df["locked_split"] == "train"]
val = df[df["locked_split"] == "validation"]
test = df[df["locked_split"] == "test"]

# Vectorizer sirf train data pe fit hota hai (no leakage)
vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")
Xtr = vec.fit_transform(train["text"])

clf = LogisticRegression(max_iter=1000, class_weight="balanced")
clf.fit(Xtr, train["label"])

print("=== VALIDATION ===")
print(classification_report(val["label"], clf.predict(vec.transform(val["text"]))))

# Test set sirf ek baar, final number ke liye
pred = clf.predict(vec.transform(test["text"]))
print("=== TEST ===")
print(classification_report(test["label"], pred))
print("Confusion matrix:")
print(confusion_matrix(test["label"], pred))

os.makedirs("models", exist_ok=True)
joblib.dump(vec, "models/vectorizer.joblib")
joblib.dump(clf, "models/logreg.joblib")
print("Model saved in models/")
