import csv
import json
from pathlib import Path

source = Path("results/semantic_judgments_v2.jsonl")
output = Path("results/manual_review_all.jsonl")
audit = Path("results/manual_audit_40.csv")

rows = [json.loads(line) for line in source.open() if line.strip()]
labels = {}

if audit.exists():
    with audit.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["human_label"]:
                labels[int(row["row_id"])] = {
                    "label": row["human_label"],
                    "source": "chat_assisted_provisional"
                }

if output.exists():
    for line in output.open():
        if line.strip():
            record = json.loads(line)
            labels[record["row_id"]] = record

print(f"Loaded {len(rows)} responses.")
print(f"Existing labels: {len(labels)} (including provisional audit labels)")
print("1=CORRECT  0=INCORRECT  ?=AMBIGUOUS  s=SKIP  q=QUIT")

for row in rows:
    rid = row["row_id"]
    if rid in labels:
        continue

    print(f"\n[{rid+1}/{len(rows)}] {row['condition']}")
    print(f"WORD: {row['word']} → {row['meaning']}")
    print(f"SENTENCE: {row['response']}")

    while True:
        answer = input("LABEL: ").strip().lower()
        if answer in {"1", "0", "?", "s", "q"}:
            break
        print("Enter 1, 0, ?, s, or q.")

    if answer == "q":
        break
    if answer == "s":
        continue

    label = {"1": "CORRECT", "0": "INCORRECT", "?": "AMBIGUOUS"}[answer]
    record = {
        "row_id": rid,
        "label": label,
        "source": "manual_review"
    }

    with output.open("a") as f:
        f.write(json.dumps(record) + "\n")

    labels[rid] = record

print(f"\nProgress: {len(labels)}/{len(rows)} labeled (includes provisional labels)")
print(f"New manual labels saved to {output}")
