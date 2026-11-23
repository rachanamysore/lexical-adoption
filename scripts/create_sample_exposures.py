import csv
import json
from pathlib import Path

with open("data/processed/train_words.csv", newline="", encoding="utf-8") as f:
    vocabulary = list(csv.DictReader(f))

word = next(row for row in vocabulary if row["fake_lemma"] == "pircabard")

examples = [
    {
        "word": word["fake_lemma"],
        "meaning": word["lemma"],
        "pos": word["pos"],
        "context": "learning",
        "sentence": "Maya was pircabard to learn French and practiced every evening."
    },
    {
        "word": word["fake_lemma"],
        "meaning": word["lemma"],
        "pos": word["pos"],
        "context": "learning",
        "sentence": "The pircabard student arrived early for her first French lesson."
    },
    {
        "word": word["fake_lemma"],
        "meaning": word["lemma"],
        "pos": word["pos"],
        "context": "travel",
        "sentence": "After months of planning, Ravi was pircabard to begin his trip."
    },
    {
        "word": word["fake_lemma"],
        "meaning": word["lemma"],
        "pos": word["pos"],
        "context": "career",
        "sentence": "The new employee was pircabard to start working on the project."
    }
]

output = Path("data/exposures/sample_pircabard.jsonl")

with output.open("w", encoding="utf-8") as f:
    for example in examples:
        f.write(json.dumps(example, ensure_ascii=False) + "\n")

print(f"Created {len(examples)} exposure examples")
print(f"Saved to: {output}")
