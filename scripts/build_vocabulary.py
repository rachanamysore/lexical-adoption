import csv
import random
from pathlib import Path
from collections import defaultdict

random.seed(42)

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = {
    "NOUN": 35,
    "VERB": 35,
    "ADJ": 35,
    "ADV": 23,
}

# Step 1: Collect candidate word-meaning pairs
candidates = defaultdict(list)

for file in sorted(RAW_DIR.glob("*_prob*_of_5.csv")):
    with file.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pos = row["pos"].strip()
            if pos not in TARGETS:
                continue

            candidates[pos].append({
                "fake_lemma": row["fake_lemma"].strip().lower(),
                "lemma": row["lemma"].strip().lower(),
                "pos": pos,
                "definition": row["definition"],
                "sentence": row["sentence"],
                "source_file": file.name,
                "source_id": row["id"],
            })

# Step 2: Select distinct words and meanings
selected = []
used_fake_words = set()
used_meanings = defaultdict(set)

for pos, target in TARGETS.items():
    pool = candidates[pos][:]
    random.shuffle(pool)

    count = 0

    for row in pool:
        word = row["fake_lemma"]
        meaning = row["lemma"]

        if word in used_fake_words:
            continue

        if meaning in used_meanings[pos]:
            continue

        selected.append(row)
        used_fake_words.add(word)
        used_meanings[pos].add(meaning)
        count += 1

        if count == target:
            break

    print(f"{pos}: selected {count}/{target}")

# Step 3: Save the curated vocabulary
output_path = OUT_DIR / "vocabulary_128.csv"

fieldnames = [
    "fake_lemma", "lemma", "pos", "definition",
    "sentence", "source_file", "source_id"
]

with output_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(selected)

print(f"\nTotal selected: {len(selected)}")
print(f"Saved to: {output_path}")
