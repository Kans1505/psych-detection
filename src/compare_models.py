import os
import sys
import time
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, ConfusionMatrixDisplay

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

# 1. Data load aur split (locked_split, leakage nahi)
df = pd.read_csv("data/dataset.csv").dropna(subset=["text", "label"])
train = df[df["locked_split"] == "train"].copy()
val = df[df["locked_split"] == "validation"].copy()
test = df[df["locked_split"] == "test"].copy()
for part in (train, val, test):
    part["clean"] = part["text"].apply(clean_text)

# 2. TF-IDF sirf train par fit hota hai
vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
Xtr = vec.fit_transform(train["clean"])
Xva = vec.transform(val["clean"])
Xte = vec.transform(test["clean"])

# 3. Models (same features, same data)
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "NaiveBayes": MultinomialNB(),
    "LinearSVM": LinearSVC(class_weight="balanced"),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42
    ),
}

rows = []
fitted = {}
for name, model in models.items():
    print(f"Training {name} ...")
    start = time.time()
    model.fit(Xtr, train["label"])
    secs = time.time() - start

    # Validation: model chunne ke liye
    val_pred = model.predict(Xva)
    # Test: sirf report ke liye, chunav mein use nahi hota
    test_pred = model.predict(Xte)

    rows.append({
        "model": name,
        "val_accuracy": round(accuracy_score(val["label"], val_pred), 4),
        "val_macro_f1": round(f1_score(val["label"], val_pred, average="macro"), 4),
        "test_accuracy": round(accuracy_score(test["label"], test_pred), 4),
        "test_macro_f1": round(f1_score(test["label"], test_pred, average="macro"), 4),
        "train_seconds": round(secs, 1),
    })
    fitted[name] = (model, test_pred)

results = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
print("\n=== MODEL COMPARISON (sorted by VALIDATION macro F1) ===")
print(results.to_string(index=False))

os.makedirs("evaluation", exist_ok=True)
results.to_csv("evaluation/model_comparison.csv", index=False)

# 4. Best model (validation ke hisaab se) ka confusion matrix test par
best_name = results.iloc[0]["model"]
best_model, best_pred = fitted[best_name]
print(f"\nBest model by validation macro F1: {best_name}")

ConfusionMatrixDisplay.from_predictions(test["label"], best_pred, xticks_rotation=45)
plt.title(f"Test confusion matrix: {best_name}")
plt.tight_layout()
plt.savefig("evaluation/confusion_best_model.png", dpi=120)
plt.close()
print("Saved: evaluation/model_comparison.csv and evaluation/confusion_best_model.png")