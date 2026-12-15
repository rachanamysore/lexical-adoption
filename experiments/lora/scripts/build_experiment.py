import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ollama import chat

MODEL = "qwen2.5:7b"
VOCAB = Path("data/processed/train_words.csv")
OUTPUT = Path("data/exposures/experiment_candidates.jsonl")
REPORT = Path("data/exposures/experiment_report.json")

CONTEXTS = [
    "education",
    "workplace",
    "family_and_social",
    "travel_and_outdoors",
]

CONDITIONS = {
    "low_freq_low_div": (4, 1),
    "low_freq_high_div": (4, 4),
    "high_freq_low_div": (16, 1),
    "high_freq_high_div": (16, 4),
}

def generate_originals(row, context, count):
    meaning = row["lemma"]
    definition = re.sub(
        rf"\b{re.escape(row['fake_lemma'])}\b",
        meaning,
        row["definition"],
        flags=re.IGNORECASE,
    )
    pos = row["pos"]

    prompt = f"""
Generate {count} natural English sentences.

Target word: {meaning}
Part of speech: {pos}
Precise meaning: {definition}
Setting: {context}

Requirements:
- Use the exact target word "{meaning}" once per sentence.
- Preserve its precise intended sense.
- Use natural grammar.
- For verbs, use the base form in a grammatical construction.
- Include contextual evidence supporting the intended meaning.
- Use different events and sentence structures.
- Avoid dictionary-style explanations.
- Output only sentences, one per line.
"""

    response = chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.6, "num_predict": 900},
    )
    return response.message.content.splitlines()

def transform(line, row):
    meaning = row["lemma"]
    invented = row["fake_lemma"]

    sentence = re.sub(
        r"^\s*(?:[-*]|\d+[.)])\s*",
        "",
        line,
    ).strip()

    pattern = re.compile(rf"\b{re.escape(meaning)}\b", re.I)

    if len(pattern.findall(sentence)) != 1:
        return None

    if len(sentence.split()) < 6:
        return None

    transformed = pattern.sub(invented, sentence)

    if re.search(rf"\b{re.escape(meaning)}\b", transformed, re.I):
        return None

    return transformed

def main():
    with VOCAB.open(newline="", encoding="utf-8") as f:
        vocabulary = list(csv.DictReader(f))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    all_records = []
    report = {}
    total_words = len(vocabulary)

    for index, row in enumerate(vocabulary, 1):
        word = row["fake_lemma"]
        pool = defaultdict(list)

        for context in CONTEXTS:
            seen = set()

            for attempt in range(3):
                if len(pool[context]) >= 16:
                    break

                needed = 16 - len(pool[context])
                try:
                    originals = generate_originals(
                        row, context, min(needed + 4, 20)
                    )
                except Exception as e:
                    print(f"ERROR {word}/{context}: {e}")
                    continue

                for original in originals:
                    transformed = transform(original, row)
                    if not transformed:
                        continue

                    if transformed.lower() in seen:
                        continue

                    seen.add(transformed.lower())
                    pool[context].append(transformed)

                    if len(pool[context]) >= 16:
                        break

        word_report = {}

        for condition, (frequency, diversity) in CONDITIONS.items():
            selected = []

            if diversity == 1:
                low_context = CONTEXTS[(index - 1) % len(CONTEXTS)]
                selected = [
                    (low_context, sentence)
                    for sentence in pool[low_context][:frequency]
                ]
            else:
                per_context = frequency // len(CONTEXTS)
                for context in CONTEXTS:
                    selected.extend(
                        (context, sentence)
                        for sentence in pool[context][:per_context]
                    )

            word_report[condition] = len(selected)

            for exposure_index, (context, sentence) in enumerate(
                selected, 1
            ):
                all_records.append({
                    "word": word,
                    "meaning": row["lemma"],
                    "pos": row["pos"],
                    "definition": row["definition"],
                    "condition": condition,
                    "context": context,
                    "exposure_index": exposure_index,
                    "sentence": sentence,
                    "review_status": "unreviewed",
                })

        report[word] = word_report
        print(f"[{index}/{total_words}] {word} complete", flush=True)

    with OUTPUT.open("w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    REPORT.write_text(json.dumps(report, indent=2))

    counts = Counter(r["condition"] for r in all_records)

    print("\n=== EXPERIMENT DATASET ===")
    for condition in CONDITIONS:
        print(f"{condition}: {counts[condition]} exposures")

    print(f"\nTotal records: {len(all_records)}")
    print(f"Saved: {OUTPUT}")
    print(f"Report: {REPORT}")

if __name__ == "__main__":
    main()
