import json
import csv
from pathlib import Path
from collections import Counter, defaultdict
import random

root = Path("experiments/lora")
out = root / "results/phase3"

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

original = read_jsonl(
    root / "data/original_results/lora_eval_full.jsonl"
)

generated = read_jsonl(
    out / "lora_free_generation_scores.jsonl"
)

semantic = read_jsonl(
    root / "data/original_results/semantic_judgments_v2.jsonl"
)

assert len(original) == 900
assert len(generated) == 4500
assert len(semantic) == 313

adopted_original = [
    r for r in original if r["adopted"]
]

assert len(adopted_original) == 313

labels = {}

def add_label(row_id, label):

    row_id = int(row_id)
    label = label.strip().upper()

    assert label in [
        "CORRECT",
        "INCORRECT",
        "AMBIGUOUS"
    ]

    assert 0 <= row_id < len(adopted_original)

    if row_id in labels:
        assert labels[row_id] == label

    labels[row_id] = label

with (
    root / "data/original_results/manual_audit_40.csv"
).open() as f:

    for r in csv.DictReader(f):
        add_label(r["row_id"], r["human_label"])

for path in [
    root / "data/original_results/manual_review_all.jsonl",
    root / "data/supplementary_results/balanced_verification_labels.jsonl"
]:

    for r in read_jsonl(path):
        add_label(r["row_id"], r["label"])

assert len(labels) == 134

print("Existing human annotations:", len(labels))
print("Existing label distribution:", dict(Counter(labels.values())))

def semantic_key(r):

    return (
        r["word"],
        r["meaning"],
        r["context"],
        r["response"]
    )

existing = defaultdict(set)

for row_id, label in labels.items():

    r = adopted_original[row_id]

    s = semantic[row_id]

    assert int(s["row_id"]) == row_id

    for field in [
        "condition",
        "word",
        "meaning",
        "context",
        "response"
    ]:
        assert r[field] == s[field]

    existing[semantic_key(r)].add(label)

adopted = [
    r for r in generated
    if r["adopted"]
]

assert len(adopted) == 601

groups = defaultdict(list)

for r in adopted:
    groups[semantic_key(r)].append(r)

keys = sorted(groups)

random.Random(42).shuffle(keys)

review_rows = []
mapping = []
reused = []

for i, key in enumerate(keys, 1):

    review_id = f"GEN_{i:04d}"

    word, meaning, context, response = key

    known = existing.get(key, set())

    label = (
        next(iter(known))
        if len(known) == 1
        else None
    )

    item = {
        "review_id": review_id,
        "word": word,
        "meaning": meaning,
        "context": context,
        "response": response,
        "human_label": label or ""
    }

    if label is None:
        review_rows.append(item)
    else:
        reused.append(item)

    for r in groups[key]:

        mapping.append({
            "review_id": review_id,
            "model_condition": r["model_condition"],
            "intervention": r["intervention"],
            "prompt_id": r["prompt_id"],
            "word": word,
            "human_label": label,
            "annotation_source": (
                "existing_exact_human_annotation"
                if label is not None
                else "pending_blinded_review"
            )
        })

assert len(mapping) == len(adopted)

assert len(review_rows) + len(reused) == len(groups)

fields = [
    "review_id",
    "word",
    "meaning",
    "context",
    "response",
    "human_label"
]

review_path = out / "lora_generation_blinded_review.csv"

with review_path.open("w", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(review_rows)

reused_path = out / "lora_generation_reused_annotations.csv"

with reused_path.open("w", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(reused)

mapping_path = out / "lora_generation_annotation_mapping.jsonl"

with mapping_path.open("w") as f:

    for r in mapping:
        f.write(json.dumps(r) + "\n")

print("\nSEMANTIC REVIEW PREPARATION SUMMARY")
print("Generated responses:", len(generated))
print("Lexically adopted responses:", len(adopted))
print("Unique semantic review cases:", len(groups))
print("Reused human-reviewed cases:", len(reused))
print("New cases requiring review:", len(review_rows))

print(
    "Generated responses covered by existing labels:",
    sum(r["human_label"] is not None for r in mapping)
)

print(
    "Generated responses requiring new labels:",
    sum(r["human_label"] is None for r in mapping)
)

print("Blinded review file:", review_path)
print("Reused annotations:", reused_path)
print("Annotation mapping:", mapping_path)
print("SEMANTIC REVIEW PREPARATION COMPLETE")
