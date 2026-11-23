import csv

with open("data/processed/train_words.csv", newline="", encoding="utf-8") as f:
    vocabulary = list(csv.DictReader(f))

word = next(row for row in vocabulary if row["pos"] == "ADJ")

print("Invented word:", word["fake_lemma"])
print("English meaning:", word["lemma"])
print("Part of speech:", word["pos"])
print("Definition:", word["definition"])
print("Original sentence:", word["sentence"])
