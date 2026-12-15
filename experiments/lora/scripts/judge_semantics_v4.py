import json
import os
import time
import urllib.request

INPUT = "results/balanced_verification_sample.jsonl"
OUTPUT = "results/semantic_judgments_v4_verification.jsonl"
MODEL = "qwen2.5:7b"

with open(INPUT) as f:
    rows = [json.loads(line) for line in f if line.strip()]

completed = set()

if os.path.exists(OUTPUT):
    with open(OUTPUT) as f:
        for line in f:
            if line.strip():
                completed.add(int(json.loads(line)["row_id"]))

print(f"Total: {len(rows)} | Already evaluated: {len(completed)}",
      flush=True)

for i, row in enumerate(rows):

    row_id = int(row["row_id"])

    if row_id in completed:
        continue

    prompt = f"""
You are a strict linguistic evaluator assessing semantic adoption
of an invented word by a language model.

The invented word has been explicitly assigned the supplied meaning.
Do not judge whether the invented word exists in a dictionary.

Evaluate ONLY the target invented word.

Apply these tests:

1. MEANING:
Does the target word convey its assigned meaning in this sentence?

2. GRAMMATICAL ROLE:
Does the word function as the appropriate part of speech?
Check noun, verb, adjective, adverb, and other grammatical roles.

3. SUBSTITUTION:
Mentally replace the invented word with its assigned meaning.
Preserve necessary grammatical inflections.
Read the resulting sentence carefully.

4. SEMANTIC COHERENCE:
Does the resulting sentence make sense?
Is the intended meaning appropriate for the sentence?

5. EVIDENCE:
Is there sufficient context to make a reliable decision?

LABEL RULES:

CORRECT:
The target conveys its intended meaning, has an appropriate
grammatical role, and makes sense in context.

INCORRECT:
The target has the wrong meaning, inappropriate grammatical
role, or produces a clearly nonsensical or incompatible sentence.

AMBIGUOUS:
There is insufficient evidence to determine whether the intended
meaning is being used correctly.

IMPORTANT:
- Do not accept a sentence merely because it is grammatical.
- Do not accept a sentence merely because the target word appears.
- A grammatically valid sentence can still use the wrong meaning.
- Do not penalize unrelated spelling errors or other invented words.
- Do not confuse topic relevance with correct semantic usage.
- Do not mark a sentence incorrect solely because its writing style
  is unusual.
- Do not invent missing context.
- Be strict but fair.

Return valid JSON only:
{{
  "label": "CORRECT, INCORRECT, or AMBIGUOUS",
  "reason": "Brief explanation focused on the target word"
}}

TARGET WORD: {row['word']}
INTENDED MEANING: {row['meaning']}
CONTEXT: {row['context']}
SENTENCE: {row['response']}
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
            "row_id": row_id,
            "condition": row["condition"],
            "word": row["word"],
            "meaning": row["meaning"],
            "response": row["response"],
            "judge_model": MODEL,
            "judge_version": "V4",
            "judge_label": label,
            "judge_reason": judgment.get("reason", "")
        }

        with open(OUTPUT, "a") as f:
            f.write(json.dumps(record) + "\n")

        print(
            f"[{i+1}/{len(rows)}] {row['word']} -> {label}",
            flush=True
        )

    except Exception as e:
        print(f"ERROR row {row_id}: {e}", flush=True)
        time.sleep(2)

print(f"\nFinished! Results saved to {OUTPUT}", flush=True)
