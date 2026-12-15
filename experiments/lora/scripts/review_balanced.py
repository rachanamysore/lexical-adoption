import json
from pathlib import Path

source = Path("results/balanced_verification_sample.jsonl")
output = Path("results/balanced_verification_labels.jsonl")

rows = [json.loads(line) for line in source.open() if line.strip()]
done = set()

if output.exists():
    for line in output.open():
        if line.strip():
            done.add(json.loads(line)["row_id"])

print(f"Completed: {len(done)}/{len(rows)}")
print("1=CORRECT  0=INCORRECT  ?=AMBIGUOUS  q=QUIT")

for row in rows:
    if row["row_id"] in done:
        continue

    print(f"\n[{len(done)+1}/{len(rows)}] {row['condition']}")
    print(f"WORD: {row['word']} → {row['meaning']}")
    print(f"SENTENCE: {row['response']}")

    while True:
        answer = input("LABEL: ").strip().lower()
        if answer in {"1", "0", "?", "q"}:
            break

    if answer == "q":
        break

    label = {"1": "CORRECT", "0": "INCORRECT", "?": "AMBIGUOUS"}[answer]

    with output.open("a") as f:
        f.write(json.dumps({
            "row_id": row["row_id"],
            "label": label,
            "source": "balanced_verification"
        }) + "\n")

    done.add(row["row_id"])

print(f"\nSaved: {len(done)}/{len(rows)}")
