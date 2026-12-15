import json
from pathlib import Path
from ollama import chat

INPUT = Path("data/exposures/candidate_exposures.jsonl")
OUTPUT = Path("data/exposures/reviewed_exposures.jsonl")

def review(record):
    prompt = f"""
You are reviewing a synthetic lexical-adoption dataset.

Invented word: {record['word']}
Part of speech: {record['pos']}
Intended meaning: {record['meaning']}
Precise definition: {record['definition']}
Requested context: {record['context']}

Sentence:
{record['sentence']}

Evaluate:
1. Does the invented word express the precise intended meaning?
2. Is its grammatical usage natural for the part of speech?
3. Is the sentence logically and factually coherent?
4. Does it fit the requested context?
5. Does it avoid explicitly defining or translating the word?

Respond ONLY with valid JSON:
{{
  "semantic_correct": true,
  "grammar_correct": true,
  "coherent": true,
  "context_correct": true,
  "no_definition_leakage": true,
  "reason": "Brief explanation"
}}
"""
    response = chat(
        model="qwen2.5:7b",
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0, "num_predict": 250},
    )
    return json.loads(response.message.content)

with INPUT.open(encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

# Review difficult verb examples first.
problem_words = {
    "covase", "ardive", "carkaran", "luest", "peadfal"
}

selected = []
for word in sorted(problem_words):
    examples = [r for r in records if r["word"] == word]
    selected.extend(examples[:3])

records = selected

with OUTPUT.open("w", encoding="utf-8") as out:
    for i, record in enumerate(records, 1):
        try:
            result = review(record)
            record["quality_review"] = result

            checks = [
                "semantic_correct",
                "grammar_correct",
                "coherent",
                "context_correct",
                "no_definition_leakage",
            ]

            record["quality_pass"] = all(
                result.get(key) is True for key in checks
            )

            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()

            status = "PASS" if record["quality_pass"] else "FLAG"
            print(
                f"[{i}/{len(records)}] "
                f"{record['word']}: {status}",
                flush=True,
            )

        except Exception as e:
            print(f"[{i}/{len(records)}] ERROR: {e}", flush=True)

print(f"\nReview saved to {OUTPUT}")
