import json
from pathlib import Path
from collections import Counter

SOURCE = Path("data/exposures/experiment_candidates.jsonl")
OUTPUT = Path("data/mlx_v2")

PROMPT = (
    "Write one natural sentence about {meaning} "
    "in the context of {context}."
)

records = []

with SOURCE.open() as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

counts = Counter()

for record in records:
    condition = record["condition"]
    folder = OUTPUT / condition
    folder.mkdir(parents=True, exist_ok=True)

    example = {
        "messages": [
            {
                "role": "user",
                "content": PROMPT.format(
                    meaning=record["meaning"],
                    context=record["context"]
                )
            },
            {
                "role": "assistant",
                "content": record["sentence"]
            }
        ]
    }

    with (folder / "train.jsonl").open("a") as f:
        f.write(json.dumps(example) + "\n")

    counts[condition] += 1

print("\nREVISED TRAINING DATA CREATED")
for condition, count in sorted(counts.items()):
    print(f"{condition}: {count} examples")

print("\nOutput directory:", OUTPUT)
