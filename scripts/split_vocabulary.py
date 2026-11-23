import csv
import random
from collections import defaultdict
from pathlib import Path

rng = random.Random(42)

input_path = Path("data/processed/vocabulary_128.csv")
output_dir = Path("data/processed")

with input_path.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

groups = defaultdict(list)
for row in rows:
    groups[row["pos"]].append(row)

test_counts = {
    "NOUN": 4,
    "VERB": 4,
    "ADJ": 4,
    "ADV": 4,
}

train, test = [], []

for pos in ["NOUN", "VERB", "ADJ", "ADV"]:
    group = sorted(groups[pos], key=lambda x: x["fake_lemma"])
    rng.shuffle(group)
    n = test_counts[pos]
    test.extend(group[:n])
    train.extend(group[n:])

fieldnames = list(rows[0].keys())

for name, data in [("train_words.csv", train), ("test_words.csv", test)]:
    path = output_dir / name
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
    print(f"{name}: {len(data)} words")

print("Word overlap:", len(
    {r["fake_lemma"] for r in train} &
    {r["fake_lemma"] for r in test}
))
