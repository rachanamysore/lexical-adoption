import json
from ollama import chat

INPUT = "data/exposures/reviewed_exposures.jsonl"

with open(INPUT, encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

for record in records:
    prompt = f"""
You are reading a sentence containing an unfamiliar invented word.

Sentence: {record['sentence']}
Invented word: {record['word']}

Infer the meaning of the invented word using ONLY
the information available in the sentence.

If the meaning cannot be determined, say "unclear".

Respond with a short phrase describing its likely meaning.
Do not provide an explanation.
"""

    response = chat(
        model="qwen2.5:7b",
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "num_predict": 60},
    )

    print("\n" + "=" * 60)
    print("WORD:", record["word"])
    print("SENTENCE:", record["sentence"])
    print("EXPECTED:", record["meaning"])
    print("INFERRED:", response.message.content.strip())
