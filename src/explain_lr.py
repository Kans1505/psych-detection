import os
import sys
import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_text import LimeTextExplainer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

vec = joblib.load("models/vectorizer.joblib")
clf = joblib.load("models/logreg.joblib")

# 1. SHAP: model ke liye sabse important words (global)
df = pd.read_csv("data/dataset.csv").dropna(subset=["text"])
sample_texts = df["text"].sample(300, random_state=42).apply(clean_text)
X_sample = vec.transform(sample_texts).toarray()

explainer = shap.LinearExplainer(clf, X_sample)
vals = np.array(explainer.shap_values(X_sample))

# Multiclass output ka shape alag ho sakta hai, isliye dono cases handle kiye
if vals.ndim == 3 and vals.shape[0] == len(clf.classes_):
    importance = np.abs(vals).mean(axis=(0, 1))
elif vals.ndim == 3:
    importance = np.abs(vals).mean(axis=(0, 2))
else:
    importance = np.abs(vals).mean(axis=0)

feature_names = np.array(vec.get_feature_names_out())
top = np.argsort(importance)[::-1][:20]
result = pd.DataFrame({"feature": feature_names[top], "mean_abs_shap": importance[top].round(5)})
print("=== SHAP: top 20 words (model ke liye, medical evidence nahi) ===")
print(result.to_string(index=False))

os.makedirs("evaluation", exist_ok=True)
result.to_csv("evaluation/shap_top_words.csv", index=False)

# 2. LIME: ek example text ki explanation
text = df["text"].iloc[0]
lime_explainer = LimeTextExplainer(class_names=list(clf.classes_))

def predict_fn(texts):
    return clf.predict_proba(vec.transform([clean_text(t) for t in texts]))

exp = lime_explainer.explain_instance(text, predict_fn, num_features=8, num_samples=300)
print("\n=== LIME: ek example ki explanation ===")
print("Text:", text[:200], "...")
for word, weight in exp.as_list():
    print(f"{word:20s} {weight:+.4f}")

print("\nSaved: evaluation/shap_top_words.csv")