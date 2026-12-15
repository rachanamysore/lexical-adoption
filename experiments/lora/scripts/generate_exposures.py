import csv
import json
import re
import time
from pathlib import Path

from ollama import chat

MODEL = "qwen2.5:7b"
INPUT = Path("data/processed/train_words.csv")
OUTPUT = Path("data/exposures/candidate_exposures.jsonl")

CONTEXTS = [
    "a classroom lesson, experiment, or educational activity",
    "a workplace task, business decision, or professional challenge",
    "a family interaction, friendship, or social gathering",
    "a journey, outdoor activity, or everyday personal errand",
]

with INPUT.open(newline="", encoding="utf-8") as f:
    vocabulary = list(csv.DictReader(f))

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

def generate(word, meaning, pos, definition, context):
    prompt = f"""
You are generating natural English sentences for a linguistic experiment.

Invented word: {word}
Part of speech: {pos}
English meaning: {meaning}
Precise definition: {definition}
Situation: {context}

Generate exactly 4 different, natural English sentences.

Rules:
1. Every sentence must use "{word}" exactly once.
2. Use the invented word with its correct grammatical role.
3. Preserve the precise definition, not an unrelated sense.
4. Show the meaning naturally through actions, events, or consequences.
5. Never explicitly define, explain, or translate the invented word.
6. Do not use the English meaning "{meaning}", its grammatical
   variations, or direct synonyms.
7. Avoid sentences that read like dictionary definitions.
8. Use four distinct situations within the requested context.
9. Prefer everyday, idiomatic English over technical explanations.
7. Do not use numbered lists, explanations, or headings.
8. Output exactly 4 sentences, one per line.
"""
    response = chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.7, "num_predict": 350},
    )
    return response.message.content or ""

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
