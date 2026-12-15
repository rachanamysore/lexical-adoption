import csv
import json
import os
import time
import urllib.request

INPUT = "results/semantic_review.csv"
OUTPUT = "results/semantic_judgments_v3.jsonl"
MODEL = "qwen2.5:7b"

with open(INPUT, newline="") as f:
    rows = list(csv.DictReader(f))

completed = set()
if os.path.exists(OUTPUT):
    with open(OUTPUT) as f:
        for line in f:
            if line.strip():
                completed.add(json.loads(line)["row_id"])

print(f"Total: {len(rows)} | Already evaluated: {len(completed)}", flush=True)

for i, row in enumerate(rows):
    if i in completed:
        continue

    prompt = f"""You are evaluating whether a language model learned the meaning of an invented word.

The invented word is DEFINED to mean the supplied English word.
It is intentionally absent from dictionaries.

Evaluate ONLY whether the TARGET invented word is used with its intended meaning and appropriate grammatical role.

Do not penalize unrelated typos, other invented words, or failure to follow a requested topic.
Do not automatically accept a sentence merely because it contains the target word.

Examples:

Word: clighton | Meaning: sunset
Sentence: We watched the clighton over the ocean.
Label: CORRECT
Reason: Watching the sunset is natural.

Word: denterp | Meaning: student
Sentence: The denterp of the new semester brought new students.
Label: INCORRECT
Reason: A student cannot represent the beginning of a semester.

Word: moripy | Meaning: heavy
Sentence: The moripy of the wind surprised everyone.
Label: INCORRECT
Reason: Heavy is an adjective but is used as a noun.

Word: foustead | Meaning: defeat
Sentence: The team tried to foustead the competition, despite other mistakes.
Label: CORRECT
Reason: Defeat the competition is appropriate.

Word: cloge | Meaning: research
Sentence: The team's cloge on navigation systems.
Label: AMBIGUOUS
Reason: The noun usage is appropriate, but the fragment provides limited evidence.

Now evaluate:

Word: {row['word']}
Meaning: {row['meaning']}
Sentence: {row['response']}

Return JSON with:
"label": "CORRECT", "INCORRECT", or "AMBIGUOUS"
"reason": A brief explanation of the TARGET word's usage.
"""

    payload = json.dumps({
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0}
    }).encode()

    try:
        request = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.load(response)

        judgment = json.loads(result["response"])
        label = str(judgment.get("label", "")).upper().strip()

        if label not in {"CORRECT", "INCORRECT", "AMBIGUOUS"}:
            label = "AMBIGUOUS"

        record = {
            "row_id": i,
            **row,
            "judge_model": MODEL,
            "judge_label": label,
            "judge_reason": judgment.get("reason", "")
        }

        with open(OUTPUT, "a") as f:
            f.write(json.dumps(record) + "\n")

        print(f"{i+1}/{len(rows)} | {row['condition']} | {label}", flush=True)

    except Exception as e:
        print(f"ERROR at row {i+1}: {e}", flush=True)
        time.sleep(2)

print(f"Finished! Results saved to {OUTPUT}", flush=True)
