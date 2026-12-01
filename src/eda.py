import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # chart file mein save hoga, window nahi khulegi
import matplotlib.pyplot as plt

df = pd.read_csv("data/dataset.csv").dropna(subset=["text", "label"])
df["word_count"] = df["text"].str.split().str.len()

print("=== Rows and columns ===")
print(df.shape)

print("\n=== Label distribution ===")
counts = df["label"].value_counts()
print(counts)
print("\nPercentage:")
print((counts / len(df) * 100).round(1))

print("\n=== Word count per label ===")
print(df.groupby("label")["word_count"].describe()[["mean", "50%", "min", "max"]].round(1))

print("\n=== Split distribution (locked_split) ===")
print(pd.crosstab(df["label"], df["locked_split"]))

os.makedirs("evaluation", exist_ok=True)

# Chart 1: class balance
plt.figure(figsize=(8, 4))
counts.plot(kind="bar", color="steelblue")
plt.title("Class distribution")
plt.ylabel("Number of samples")
plt.tight_layout()
plt.savefig("evaluation/class_distribution.png", dpi=120)
plt.close()

# Chart 2: word count distribution
plt.figure(figsize=(8, 4))
df["word_count"].clip(upper=300).hist(bins=50, color="seagreen")
plt.title("Word count per text (clipped at 300)")
plt.xlabel("Words")
plt.ylabel("Samples")
plt.tight_layout()
plt.savefig("evaluation/word_count_hist.png", dpi=120)
plt.close()

print("\nCharts saved in evaluation/")