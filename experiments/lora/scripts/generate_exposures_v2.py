import csv
import json
import re
import time
from pathlib import Path

from ollama import chat

MODEL = "qwen2.5:7b"
INPUT = Path("data/processed/train_words.csv")
OUTPUT = Path("data/exposures/candidate_exposures_v2_test.jsonl")

CONTEXTS = [
    "a classroom lesson, experiment, or educational activity",
    "a workplace task, business decision, or professional challenge",
    "a family interaction, friendship, or social gathering",
    "a journey, outdoor activity, or everyday personal errand",
]

with INPUT.open(newline="", encoding="utf-8") as f:
    vocabulary = [
        row for row in csv.DictReader(f)
        if row["fake_lemma"] == "carkaran"
    ]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

def generate(word, meaning, pos, definition, context):
    prompt = f"""
You are generating sentences for a controlled lexical-learning experiment.

Invented word: {word}
Part of speech: {pos}
Intended meaning: {meaning}
Precise definition: {definition}
Setting: {context}

Generate exactly 4 natural English sentences.

Requirements:
1. Use the invented word exactly once per sentence.
2. Preserve the precise intended meaning.
3. Describe concrete events that make the meaning inferable.
4. Use four distinct situations within the requested setting.
5. Do not use the original English meaning or explicitly define the word.
6. Do not use the invented word to express a related but different action.
7. For verbs, use grammatically appropriate constructions.
8. Avoid dictionary-style explanations.
9. Output only four sentences, one per line.
"""

    response = chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.5, "num_predict": 350},
    )

    draft = response.message.content or ""

    if pos.upper() != "VERB":
        return draft

    correction_prompt = f"""
Invented verb: {word}
Meaning: {meaning}
Precise definition: {definition}

Correct the grammar of these sentences:

{draft}

Rules:
1. Preserve the intended meaning and concrete events.
2. Keep the invented word exactly as "{word}".
3. Use natural constructions such as "will {word}",
   "can {word}", or "decided to {word}".
4. Do not replace the invented word with its English meaning.
5. Do not add definitions or explanations.
6. Output exactly one corrected sentence per input sentence.
7. Output sentences only, one per line.
"""

    corrected = chat(
        model=MODEL,
        messages=[{"role": "user", "content": correction_prompt}],
        options={"temperature": 0.2, "num_predict": 350},
    )

    return corrected.message.content or ""


def parse_sentences(text, word, meaning):
    sentences = []
    word_pattern = re.compile(rf"\b{re.escape(word)}\b", re.I)
    meaning_pattern = re.compile(rf"\b{re.escape(meaning)}\w*\b", re.I)

    for line in text.splitlines():
        sentence = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        sentence = sentence.strip('"')

        if word_pattern.findall(sentence).__len__() != 1:
            continue

        if meaning_pattern.search(sentence):
            continue

        if len(sentence.split()) < 6:
            continue

        if sentence not in sentences:
            sentences.append(sentence)

    return sentences

total = 0

with OUTPUT.open("w", encoding="utf-8") as out:
    for index, row in enumerate(vocabulary, start=1):
        word = row["fake_lemma"]
        meaning = row["lemma"]
        pos = row["pos"]
        definition = row["definition"]

        for context in CONTEXTS:
            try:
                sentences = []

                for attempt in range(3):
                    response = generate(
                        word, meaning, pos, definition, context
                    )

                    candidates = parse_sentences(
                        response, word, meaning
                    )

                    for candidate in candidates:
                        if candidate not in sentences:
                            sentences.append(candidate)

                        if len(sentences) == 4:
                            break

                    if len(sentences) == 4:
                        break

                if len(sentences) < 4:
                    print(
                        f"WARNING: {word} / {context}: "
                        f"only {len(sentences)}/4 sentences"
                    )

                for sentence in sentences[:4]:
                    record = {
                        "word": word,
                        "meaning": meaning,
                        "pos": pos,
                        "definition": definition,
                        "context": context,
                        "sentence": sentence,
                        "generator": MODEL,
                        "review_status": "unreviewed",
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total += 1

                out.flush()

            except Exception as e:
                print(f"Error for {word} / {context}: {e}")

        print(f"[{index}/{len(vocabulary)}] {word} complete", flush=True)

print(f"\nGenerated {total} candidate sentences.")
print(f"Saved to: {OUTPUT}")
