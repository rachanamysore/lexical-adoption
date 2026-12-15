import json
from collections import defaultdict
from pathlib import Path

source = Path("data/exposures/experiment_candidates.jsonl")
output_dir = Path("data/lora")

groups = defaultdict(list)

with source.open() as f:
    for line in f:
        record = json.loads(line)
        groups[(record["condition"], record["word"])].append(record)

conditions = sorted({condition for condition, word in groups})

for condition in conditions:
    output = output_dir / f"{condition}.jsonl"
    count = 0

    with output.open("w") as f:
        for (group_condition, word), records in sorted(groups.items()):
            if group_condition != condition:
                continue

            for record in records:
                example = {
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Use the word '{word}' naturally in a sentence. "
                                f"Its meaning is: {record['meaning']}."
                            )
                        },
                        {
                            "role": "assistant",
                            "content": record["sentence"]
                        }
                    ]
                }

                f.write(json.dumps(example) + "\n")
                count += 1

    print(f"{condition}: {count} examples -> {output}")

print("\nLoRA dataset files created.")
