import csv
import json
import urllib.request
import random
import re
from pathlib import Path
from collections import Counter

MODEL = "qwen2.5:7b"
URL = "http://localhost:11434/api/generate"

root = Path("experiments/lora/results/phase3")

def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))

pending = read_csv(
    root / "lora_generation_blinded_review.csv"
)

reviewed = read_csv(
    root / "lora_generation_reused_annotations.csv"
)

assert len(pending) == 426
assert len(reviewed) == 134

cases = pending + reviewed

assert len(cases) == 560
assert len({r["review_id"] for r in cases}) == 560

random.Random(42).shuffle(cases)

valid_labels = {
    "CORRECT",
    "INCORRECT",
    "AMBIGUOUS"
}

output = root / "lora_generation_ai_annotations.jsonl"

completed = {}

if output.exists():

    for line in output.read_text().splitlines():

        if line.strip():

            r = json.loads(line)

            assert r["ai_label"] in valid_labels

            completed[r["review_id"]] = r

print("Total unique cases:", len(cases))
print("Previously completed:", len(completed))
print("Remaining:", len(cases) - len(completed))

def judge(r):

    prompt = f"""
You are evaluating semantic correctness of an
invented word in a generated sentence.

Invented word: {r['word']}
Intended meaning: {r['meaning']}
Requested context: {r['context']}
Generated response: {r['response']}

Determine whether the invented word is used
with its intended meaning.

Mentally substitute the intended meaning
for the invented word, allowing appropriate
grammatical inflection.

Use these labels:

CORRECT:
The sentence clearly supports the intended meaning.

INCORRECT:
The sentence clearly uses the word with a
different or incompatible meaning.

AMBIGUOUS:
The sentence does not provide enough evidence
to determine the intended meaning confidently.

Do not mark a response correct merely because
the invented word appears.

Return exactly one JSON object with two fields:
"label" and "reason".

The label must be CORRECT, INCORRECT,
or AMBIGUOUS.
The reason must be one concise sentence.
"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_predict": 256
        }
    }

    request = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        }
    )

    with urllib.request.urlopen(
        request,
        timeout=300
    ) as response:

        result = json.loads(
            response.read().decode("utf-8")
        )

    raw = result["response"]

    parsed = json.loads(raw)

    label = parsed["label"].strip().upper()
    reason = parsed["reason"].strip()

    assert label in valid_labels
    assert reason

    return label, reason, raw

with output.open("a") as f:

    for r in cases:

        key = r["review_id"]

        if key in completed:
            continue

        label, reason, raw = judge(r)

        record = {
            "review_id": key,
            "word": r["word"],
            "meaning": r["meaning"],
            "context": r["context"],
            "response": r["response"],
            "ai_label": label,
            "ai_reason": reason,
            "raw_judge_response": raw,
            "human_label": r["human_label"] or None,
            "judge_model": MODEL,
            "temperature": 0,
            "seed": 42,
            "annotation_source":
                "automated_preliminary_judgment"
        }

        f.write(json.dumps(record) + "\n")
        f.flush()

        completed[key] = record

        print(
            f"[{len(completed)}/560]",
            key,
            r["word"],
            "| AI:", label,
            flush=True
        )

assert len(completed) == 560

assert set(completed) == {
    r["review_id"] for r in cases
}

results = list(completed.values())

validation = [
    r for r in results
    if r["human_label"] is not None
]

new_annotations = [
    r for r in results
    if r["human_label"] is None
]

assert len(validation) == 134
assert len(new_annotations) == 426

agreement = sum(
    r["ai_label"] == r["human_label"]
    for r in validation
)

confusion = {
    human: {
        ai: sum(
            r["human_label"] == human
            and r["ai_label"] == ai
            for r in validation
        )
        for ai in sorted(valid_labels)
    }
    for human in sorted(valid_labels)
}

observed = agreement / len(validation)

human_counts = Counter(
    r["human_label"] for r in validation
)

ai_counts = Counter(
    r["ai_label"] for r in validation
)

expected = sum(
    human_counts[label] * ai_counts[label]
    for label in valid_labels
) / len(validation)**2

kappa = (
    (observed - expected) / (1 - expected)
    if expected < 1
    else None
)

summary = {
    "judge_model": MODEL,
    "total_unique_cases": len(results),
    "human_reference_cases": len(validation),
    "new_ai_annotated_cases": len(new_annotations),
    "exact_agreement_count": agreement,
    "exact_agreement_rate": observed,
    "cohens_kappa": kappa,
    "confusion_matrix": confusion,
    "new_ai_label_distribution": dict(
        Counter(
            r["ai_label"] for r in new_annotations
        )
    ),
    "new_human_verified_cases": 0
}

summary_path = (
    root / "lora_generation_ai_judge_validation.json"
)

summary_path.write_text(
    json.dumps(summary, indent=2) + "\n"
)

review_path = (
    root / "lora_generation_ai_review_queue.csv"
)

fields = [
    "review_id",
    "word",
    "meaning",
    "context",
    "response",
    "ai_label",
    "ai_reason",
    "human_label"
]

with review_path.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fields
    )

    writer.writeheader()

    for r in new_annotations:

        writer.writerow({
            field: r.get(field) or ""
            for field in fields
        })

print("\nSEMANTIC JUDGE VALIDATION")

print(
    "Human-AI agreement:",
    agreement,
    "/",
    len(validation)
)

print(
    "Agreement percentage:",
    round(observed * 100, 4)
)

print("Cohen's kappa:", kappa)

print("\nCONFUSION MATRIX")

for label, counts in confusion.items():
    print(label, counts)

print("\nNEW AI ANNOTATIONS")

for label, count in summary[
    "new_ai_label_distribution"
].items():
    print(label, count)

print("\nTotal AI judgments:", len(results))
print("Human reference cases:", len(validation))
print("New preliminary annotations:", len(new_annotations))
print("Detailed annotations:", output)
print("Validation summary:", summary_path)
print("Human verification queue:", review_path)
print("SEMANTIC JUDGING COMPLETE")
