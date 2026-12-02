import os
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

torch.manual_seed(42)
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128
BATCH = 16
EPOCHS = 3
LR = 2e-5

df = pd.read_csv("data/dataset.csv").dropna(subset=["text", "label"])
train = df[df["locked_split"] == "train"]
val = df[df["locked_split"] == "validation"]
test = df[df["locked_split"] == "test"]

labels = sorted(train["label"].unique())
lab2id = {l: i for i, l in enumerate(labels)}
ytr = train["label"].map(lab2id).values
yva = val["label"].map(lab2id).values
yte = test["label"].map(lab2id).values

# Raw text: DistilBERT ka tokenizer khud cleaning sambhalta hai
tok = AutoTokenizer.from_pretrained(MODEL_NAME)

def encode(texts):
    enc = tok(list(texts), truncation=True, padding="max_length",
              max_length=MAX_LEN, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]

Xtr_ids, Xtr_mask = encode(train["text"])
Xva_ids, Xva_mask = encode(val["text"])
Xte_ids, Xte_mask = encode(test["text"])

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(labels)).to(device)

# Class weights: kam samples wale class ko zyada weight (baaki models jaisa)
cnt = np.bincount(ytr, minlength=len(labels))
weights = torch.tensor(len(ytr) / (len(labels) * cnt), dtype=torch.float32).to(device)
loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
opt = torch.optim.AdamW(model.parameters(), lr=LR)

loader = DataLoader(
    TensorDataset(Xtr_ids, Xtr_mask, torch.tensor(ytr)),
    batch_size=BATCH, shuffle=True)

def predict(ids, mask):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(ids), 64):
            logits = model(input_ids=ids[i:i+64].to(device),
                           attention_mask=mask[i:i+64].to(device)).logits
            preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)

best_f1, best_state, best_ep = -1, None, 0
start = time.time()
for ep in range(EPOCHS):
    model.train()
    for a, b, y in loader:
        opt.zero_grad()
        logits = model(input_ids=a.to(device), attention_mask=b.to(device)).logits
        loss = loss_fn(logits, y.to(device))
        loss.backward()
        opt.step()

    # Chunav sirf validation par
    vf1 = f1_score(yva, predict(Xva_ids, Xva_mask), average="macro")
    print(f"epoch {ep + 1}: val macro F1 = {vf1:.4f}")
    if vf1 > best_f1:
        best_f1, best_ep = vf1, ep + 1
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

secs = round(time.time() - start, 1)
model.load_state_dict(best_state)

# Test: sirf ek baar, final report ke liye
vp = predict(Xva_ids, Xva_mask)
tp = predict(Xte_ids, Xte_mask)
row = {
    "model": "DistilBERT",
    "best_epoch": best_ep,
    "val_accuracy": round(accuracy_score(yva, vp), 4),
    "val_macro_f1": round(f1_score(yva, vp, average="macro"), 4),
    "test_accuracy": round(accuracy_score(yte, tp), 4),
    "test_macro_f1": round(f1_score(yte, tp, average="macro"), 4),
    "train_seconds": secs,
}
print("\n=== DISTILBERT RESULT ===")
print(pd.DataFrame([row]).to_string(index=False))
print("\n=== TEST classification report ===")
print(classification_report(yte, tp, target_names=labels))
print("Confusion matrix (rows = true, cols = predicted, order:", labels, ")")
cm = confusion_matrix(yte, tp)
print(cm)

os.makedirs("evaluation", exist_ok=True)
pd.DataFrame([row]).to_csv("evaluation/transformer_results.csv", index=False)
pd.DataFrame(cm, index=labels, columns=labels).to_csv("evaluation/distilbert_confusion.csv")
print("Saved: evaluation/transformer_results.csv, evaluation/distilbert_confusion.csv")