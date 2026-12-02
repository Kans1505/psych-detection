import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

torch.manual_seed(42)
np.random.seed(42)

MAX_LEN = 200       # har text ke max tokens
MAX_VOCAB = 20000   # sabse common words
EMB_DIM = 100       # har word ka vector size
HIDDEN = 128        # RNN ki memory size
EPOCHS = 5
BATCH = 64
LR = 1e-3

# 1. Data load, same split jo Phase 4 mein tha
df = pd.read_csv("data/dataset.csv").dropna(subset=["text", "label"])
train = df[df["locked_split"] == "train"].copy()
val = df[df["locked_split"] == "validation"].copy()
test = df[df["locked_split"] == "test"].copy()
for part in (train, val, test):
    part["clean"] = part["text"].apply(clean_text)

labels = sorted(train["label"].unique())
lab2id = {l: i for i, l in enumerate(labels)}
ytr = torch.tensor(train["label"].map(lab2id).values, dtype=torch.long)
yva = val["label"].map(lab2id).values
yte = test["label"].map(lab2id).values

# 2. Vocabulary sirf train se banta hai (no leakage)
counts = Counter(tok for t in train["clean"] for tok in t.split())
vocab = {w: i + 2 for i, (w, n) in enumerate(counts.most_common(MAX_VOCAB - 2)) if n >= 2}
# index 0 = padding, index 1 = unknown word
VOCAB_SIZE = len(vocab) + 2


def encode(texts):
    out = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
    for i, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in t.split()][:MAX_LEN]
        out[i, :len(ids)] = ids
    return torch.tensor(out, dtype=torch.long)


Xtr = encode(train["clean"])
Xva = encode(val["clean"])
Xte = encode(test["clean"])

# Class weights: kam samples wale class ko zyada weight
cnt = np.bincount(ytr.numpy(), minlength=len(labels))
weights = torch.tensor(len(ytr) / (len(labels) * cnt), dtype=torch.float32)
loss_fn = nn.CrossEntropyLoss(weight=weights)


class TextNet(nn.Module):
    def __init__(self, cell):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, EMB_DIM, padding_idx=0)
        rnn_cls = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[cell]
        self.rnn = rnn_cls(EMB_DIM, HIDDEN, batch_first=True)
        self.fc = nn.Linear(HIDDEN, len(labels))

    def forward(self, x):
        out, _ = self.rnn(self.emb(x))          # out: (batch, seq, HIDDEN)
        mask = (x != 0).float().unsqueeze(-1)   # padding ko ignore karo
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.fc(pooled)


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(X).argmax(1).numpy()


def run(cell):
    print(f"\n--- Training {cell} ---")
    model = TextNet(cell)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xtr, ytr), batch_size=BATCH, shuffle=True
    )

    best_f1, best_acc, best_state = -1, 0, None
    start = time.time()
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        # Chunav sirf validation par
        val_pred = predict(model, Xva)
        vf1 = f1_score(yva, val_pred, average="macro")
        print(f"{cell} epoch {ep + 1}: val macro F1 = {vf1:.4f}")
        if vf1 > best_f1:
            best_f1 = vf1
            best_acc = accuracy_score(yva, val_pred)
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_pred = predict(model, Xte)
    return {
        "model": cell,
        "val_accuracy": round(best_acc, 4),
        "val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(accuracy_score(yte, test_pred), 4),
        "test_macro_f1": round(f1_score(yte, test_pred, average="macro"), 4),
        "train_seconds": round(time.time() - start, 1),
    }


rows = [run(c) for c in ["RNN", "LSTM", "GRU"]]
results = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
print("\n=== DEEP LEARNING COMPARISON (sorted by VALIDATION macro F1) ===")
print(results.to_string(index=False))

os.makedirs("evaluation", exist_ok=True)
results.to_csv("evaluation/dl_comparison.csv", index=False)
print("Saved: evaluation/dl_comparison.csv")