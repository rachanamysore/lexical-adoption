import csv
import json
import re
import random
import urllib.request
from pathlib import Path
from collections import Counter

root = Path("experiments/lora/results/phase3")

with (root / "lora_generation_reused_annotations.csv").open() as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 134

rng = random.Random(42)

cases = []

for label in ["CORRECT", "INCORRECT", "AMBIGUOUS"]:

    group = [
        r for r in rows
        if r["human_label"] == label
    ]

    cases.extend(rng.sample(group, 10))

rng.shuffle(cases)

assert len(cases) == 30

results = []

output = root / "lora_semantic_judge_v2_pilot.jsonl"

with output.open("w") as f:

    for i, r in enumerate(cases, 1):

        pattern = r"\b" + re.escape(r["word"]) + r"\b"

        substituted, replacements = re.subn(
            pattern,
            lambda m: r["meaning"],
            r["response"],
            flags=re.IGNORECASE
        )

        assert replacements >= 1

        prompt = f"""
Evaluate the semantic plausibility of the
following sentence.

Sentence:
{substituted}

Focus specifically on the expression:
{r['meaning']}

Question:
Does the surrounding sentence support a
natural and coherent use of this expression?

Ignore minor spelling, capitalization,
punctuation and grammatical mistakes.
Allow ordinary grammatical inflection.

Do not require a particular topic.
Do not reject unusual but plausible situations.

CORRECT:
The surrounding sentence clearly supports
the meaning of the expression.

INCORRECT:
The expression is clearly incompatible
with the surrounding sentence.

AMBIGUOUS:
The surrounding sentence provides insufficient
evidence to determine semantic compatibility.

Examples:

Expression: patience
Sentence: The students showed patience
while waiting for their results.
Label: CORRECT

Expression: steel
Sentence: She drank a glass of steel
because she was thirsty.
Label: INCORRECT

Expression: courage
Sentence: They discussed courage.
Label: AMBIGUOUS

Return exactly one JSON object:
{{"label": "CORRECT", "reason": "brief explanation"}}

Use the appropriate label for the actual
sentence being evaluated.
"""

        payload = {
            "model": "qwen2.5:7b",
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
            "http://localhost:11434/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )

        with urllib.request.urlopen(
            request,
            timeout=300
        ) as response:

            raw = json.loads(
                response.read().decode("utf-8")
            )["response"]

        parsed = json.loads(raw)

        label = parsed["label"].strip().upper()

        assert label in {
            "CORRECT",
            "INCORRECT",
            "AMBIGUOUS"
        }

        record = {
            **r,
            "substituted_response": substituted,
            "replacement_count": replacements,
            "ai_label": label,
            "ai_reason": parsed["reason"],
            "raw_judge_response": raw,
            "judge_protocol": "v2_substitution_pilot",
            "agreement": label == r["human_label"]
        }

        results.append(record)

        f.write(json.dumps(record) + "\n")
        f.flush()

        print(f"\n[{i}/30] {r['review_id']}")
        print("Original:", r["response"])
        print("Substituted:", substituted)
        print("Human:", r["human_label"])
        print("AI:", label)
        print("Reason:", parsed["reason"])
        print(
            "Agreement:",
            "YES" if record["agreement"] else "NO",
            flush=True
        )

agreement = sum(r["agreement"] for r in results)

print("\nV2 SEMANTIC JUDGE PILOT SUMMARY")
print("Cases:", len(results))
print("Human distribution:", dict(
    Counter(r["human_label"] for r in results)
))
print("AI distribution:", dict(
    Counter(r["ai_label"] for r in results)
))
print("Agreement:", agreement, "/ 30")
print("Agreement rate:", round(agreement / 30 * 100, 2), "%")

print("\nCONFUSION MATRIX")

for human in ["CORRECT", "INCORRECT", "AMBIGUOUS"]:

    print(human, {
        ai: sum(
            r["human_label"] == human
            and r["ai_label"] == ai
            for r in results
        )
        for ai in ["CORRECT", "INCORRECT", "AMBIGUOUS"]
    })

print("Pilot results:", output)
print("V2 SEMANTIC JUDGE PILOT COMPLETE")
