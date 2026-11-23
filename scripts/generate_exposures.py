import csv
from pathlib import Path

VOCAB_PATH = Path("data/processed/vocabulary_128.csv")
OUTPUT_DIR = Path("data/exposures")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with VOCAB_PATH.open(newline="", encoding="utf-8") as f:
    vocabulary = list(csv.DictReader(f))

print(f"Loaded {len(vocabulary)} invented words")

for pos in ["NOUN", "VERB", "ADJ", "ADV"]:
    words = [row for row in vocabulary if row["pos"] == pos]
    print(f"{pos}: {len(words)} words")

print("\nReady to generate exposure sentences.")
