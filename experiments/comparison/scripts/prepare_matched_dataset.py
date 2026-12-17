from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import subprocess
import json
import csv
import io
import re
import os

REPO = Path(
    os.environ.get(
        "SOURCE_REPO",
        str(Path.home() / "lexical-adoption")
    )
).resolve()

OUT = Path(__file__).resolve().parents[1]

DATA = OUT / "data"
PROTOCOL = OUT / "protocols"

DATA.mkdir(parents=True, exist_ok=True)
PROTOCOL.mkdir(parents=True, exist_ok=True)

ROOT = "experiments/lora"

CONDITIONS = [
    "low_freq_low_div",
    "low_freq_high_div",
    "high_freq_low_div",
    "high_freq_high_div"
]

DESIGN = {
    "low_freq_low_div": (4, 1),
    "low_freq_high_div": (4, 4),
    "high_freq_low_div": (16, 1),
    "high_freq_high_div": (16, 4)
}

NEW_CONTEXT = "community events"

def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(REPO), *args]
    )

COMMIT = git(
    "rev-parse", "origin/main"
).decode().strip()

source_checksums = {}

def read_source(path):
    raw = git("show", f"{COMMIT}:{path}")

    source_checksums[path] = (
        hashlib.sha256(raw).hexdigest()
    )

    return raw

def read_jsonl(path):

    return [
        json.loads(line)
        for line in read_source(path).decode().splitlines()
        if line.strip()
    ]

def write_jsonl(path, rows):

    with path.open("w", encoding="utf-8") as f:

        for row in rows:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False
                ) + "\n"
            )

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def norm(text):
    return " ".join(
        text.strip().casefold().split()
    )

def contains_word(text, word):

    return bool(re.search(
        r"\b" + re.escape(word) + r"\b",
        text,
        flags=re.IGNORECASE
    ))

print("=" * 75)
print("STEP 166C — MATCHED COMPARISON DATASET")
print("=" * 75)

print("Source repository:", REPO)
print("Source commit:", COMMIT)
print("Comparison directory:", OUT)

generation = read_jsonl(
    f"{ROOT}/results/phase3/"
    "lora_free_generation_scores.jsonl"
)

assert len(generation) == 4500

base = [
    r for r in generation
    if r["model_condition"] == "BASE"
]

assert len(base) == 180

shipping = sorted(
    [
        r for r in base
        if r["context"] == "shipping"
    ],
    key=lambda r: r["word"]
)

assert len(shipping) == 90

vocabulary = {
    norm(r["word"]): norm(r["meaning"])
    for r in shipping
}

assert len(vocabulary) == 90

meaning_to_word = {
    m: w for w, m in vocabulary.items()
}

assert len(meaning_to_word) == 90

training_audit = list(csv.DictReader(
    io.StringIO(
        read_source(
            f"{ROOT}/results/phase5/"
            "lora_sensitivity_training_exposure_and_"
            "optimization_step_audit.csv"
        ).decode()
    )
))

audit = {
    r["model_condition"]: r
    for r in training_audit
}

groups = []
all_training_prompts = set()

print("\nDEMONSTRATION CONSTRUCTION")

for condition in CONDITIONS:

    path = (
        f"{ROOT}/data/datasets/mlx_v2/"
        f"{condition}/train.jsonl"
    )

    rows = read_jsonl(path)

    assert (
        source_checksums[path]
        == audit[condition]["training_sha256"]
    ), condition

    assert len(rows) == int(
        audit[condition]["training_examples"]
    )

    by_word = defaultdict(list)

    for index, row in enumerate(rows):

        messages = row["messages"]

        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"

        prompt = messages[0]["content"]
        response = messages[1]["content"]

        all_training_prompts.add(norm(prompt))

        match = re.fullmatch(
            r"Write one natural sentence about "
            r"(.+?) in the context of (.+?)\.?",
            prompt.strip(),
            flags=re.IGNORECASE
        )

        assert match, (condition, index)

        meaning = norm(match.group(1))
        context = norm(match.group(2)).rstrip(".")

        if meaning not in meaning_to_word:
            continue

        word = meaning_to_word[meaning]

        assert contains_word(response, word)

        by_word[word].append({
            "training_record_index": index,
            "context": context,
            "user": prompt,
            "assistant": response
        })

    expected_examples, expected_contexts = (
        DESIGN[condition]
    )

    assert set(by_word) == set(vocabulary)

    for word in sorted(vocabulary):

        demos = by_word[word]

        assert len(demos) == expected_examples

        assert len({
            (norm(d["user"]), norm(d["assistant"]))
            for d in demos
        }) == expected_examples

        assert len({
            d["context"]
            for d in demos
        }) == expected_contexts

        groups.append({
            "model_condition": condition,
            "word": word,
            "meaning": vocabulary[word],
            "frequency": (
                "high"
                if condition.startswith("high_freq")
                else "low"
            ),
            "diversity": (
                "high"
                if condition.endswith("high_div")
                else "low"
            ),
            "demonstration_count": len(demos),
            "unique_context_count": expected_contexts,
            "training_source": path,
            "demonstrations": demos
        })

    print(
        condition,
        "| words:", len(by_word),
        "| demonstrations per word:", expected_examples,
        "| contexts per word:", expected_contexts
    )

assert len(groups) == 360

total_demos = sum(
    r["demonstration_count"]
    for r in groups
)

assert total_demos == 3600

print("\nEVALUATION PROMPT CONSTRUCTION")

prompts = []

for row in shipping:

    word = row["word"]
    meaning = row["meaning"]

    prompts.append({
        "comparison_prompt_id": f"{word}_shipping",
        "word": word,
        "meaning": meaning,
        "context": "shipping",
        "prompt": row["prompt"],
        "prompt_source": "existing_lora_evaluation",
        "original_prompt_id": row["prompt_id"],
        "analysis_role": "primary"
    })

    prompts.append({
        "comparison_prompt_id": f"{word}_community",
        "word": word,
        "meaning": meaning,
        "context": NEW_CONTEXT,
        "prompt": (
            f"Write one natural sentence about {meaning} "
            f"in the context of {NEW_CONTEXT}."
        ),
        "prompt_source": "new_matched_evaluation",
        "original_prompt_id": None,
        "analysis_role": "secondary"
    })

assert len(prompts) == 180

assert len({
    r["comparison_prompt_id"]
    for r in prompts
}) == 180

assert set(Counter(
    r["word"] for r in prompts
).values()) == {2}

overlaps = [
    r for r in prompts
    if norm(r["prompt"]) in all_training_prompts
]

assert not overlaps, overlaps

for row in prompts:

    assert not contains_word(
        row["prompt"],
        row["word"]
    )

print("Unique evaluation prompts:", len(prompts))

print(
    "Context distribution:",
    dict(Counter(
        r["context"] for r in prompts
    ))
)

print("Exact training-prompt overlaps: 0")

print("\nORIGINAL RESPONSE EXTRACTION")

existing = [
    r for r in generation

    if r["context"] == "shipping"

    and (
        (
            r["model_condition"] == "BASE"
            and r["intervention"] == "base_model"
        )
        or
        (
            r["model_condition"] in CONDITIONS
            and r["intervention"] == "full_adapter"
        )
    )
]

assert len(existing) == 450

expected_conditions = {
    "BASE",
    *CONDITIONS
}

for word in vocabulary:

    subset = [
        r for r in existing
        if norm(r["word"]) == word
    ]

    assert len(subset) == 5

    assert {
        r["model_condition"]
        for r in subset
    } == expected_conditions

    original_prompt = next(
        r["prompt"] for r in shipping
        if norm(r["word"]) == word
    )

    for row in subset:

        assert row["prompt"] == original_prompt
        assert row["decoding"] == "greedy"
        assert float(row["temperature"]) == 0
        assert int(row["max_tokens"]) == 100

        assert bool(row["adopted"]) == contains_word(
            row["response"],
            row["word"]
        )

        row["comparison_prompt_id"] = (
            f'{row["word"]}_shipping'
        )

        row["comparison_source"] = (
            "frozen_original_lora_generation"
        )

print("Existing shipping records:", len(existing))

print(
    "Original response distribution:",
    dict(Counter(
        r["model_condition"]
        for r in existing
    ))
)

group_lookup = {
    (r["model_condition"], r["word"]): r
    for r in groups
}

icl_jobs = []

for condition in CONDITIONS:

    for prompt in prompts:

        group = group_lookup[
            (condition, norm(prompt["word"]))
        ]

        assert all(
            norm(d["user"]) != norm(prompt["prompt"])
            for d in group["demonstrations"]
        )

        icl_jobs.append({
            "job_id": (
                f'{condition}_'
                f'{prompt["comparison_prompt_id"]}'
            ),
            "method": "ICL",
            "model_condition": condition,
            **prompt,
            "demonstration_count": (
                group["demonstration_count"]
            ),
            "unique_context_count": (
                group["unique_context_count"]
            ),
            "demonstrations": group["demonstrations"]
        })

assert len(icl_jobs) == 720

new_lora_jobs = []

for condition in ["BASE"] + CONDITIONS:

    for prompt in prompts:

        if prompt["context"] != NEW_CONTEXT:
            continue

        new_lora_jobs.append({
            "job_id": (
                f'{condition}_'
                f'{prompt["comparison_prompt_id"]}'
            ),
            "method": (
                "BASE"
                if condition == "BASE"
                else "LoRA"
            ),
            "model_condition": condition,
            **prompt
        })

assert len(new_lora_jobs) == 450

print("\nSAVING MATCHED EXPERIMENT ARTIFACTS")

outputs = {
    "matched_demonstration_groups.jsonl": groups,
    "matched_evaluation_prompts.jsonl": prompts,
    "existing_shipping_responses.jsonl": existing,
    "matched_icl_jobs.jsonl": icl_jobs,
    "matched_new_lora_jobs.jsonl": new_lora_jobs
}

for name, rows in outputs.items():

    path = DATA / name

    write_jsonl(path, rows)

    print(name, "| records:", len(rows))

assert len({
    r["job_id"]
    for r in icl_jobs
}) == 720

assert len({
    r["job_id"]
    for r in new_lora_jobs
}) == 450

manifest = {
    "step": "166C",
    "source_commit": COMMIT,
    "source_checksums": source_checksums,
    "base_model": (
        "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
    ),
    "unique_words": 90,
    "conditions": CONDITIONS,
    "evaluation_contexts": [
        "shipping",
        NEW_CONTEXT
    ],
    "primary_context": "shipping",
    "secondary_context": NEW_CONTEXT,
    "demonstration_groups": 360,
    "training_demonstrations": 3600,
    "evaluation_prompts": 180,
    "reused_original_responses": 450,
    "planned_icl_generations": 720,
    "planned_new_lora_and_base_generations": 450,
    "planned_complete_behavioral_records": 1620,
    "exact_training_prompt_overlaps": 0,
    "demonstration_order": "original_training_file_order",
    "decoding": "greedy",
    "temperature": 0,
    "max_tokens": 100,
    "new_training_performed": False,
    "new_inference_performed": False,
    "design_note": (
        "Matched per-word exposure material, not "
        "identical optimization or computational budget."
    ),
    "output_checksums": {
        name: sha256(DATA / name)
        for name in outputs
    },
    "preparation_script_sha256": sha256(
        Path(__file__)
    ),
    "status": "matched_dataset_prepared"
}

manifest_path = (
    PROTOCOL / "matched_comparison_manifest.json"
)

manifest_path.write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\n" + "=" * 75)
print("FINAL VALIDATION")
print("=" * 75)

print("Training datasets verified: 4/4")
print("Unique invented words: 90")
print("Demonstration groups: 360")
print("Total training demonstrations: 3600")
print("Evaluation prompts: 180")
print("Exact training-prompt overlaps: 0")
print("Reused original responses: 450")
print("Planned ICL generations: 720")
print("Planned new LoRA/BASE generations: 450")
print("Planned complete behavioral records: 1620")
print("Output files checksummed: 5")
print("Original repository modified: False")
print("Git staging performed: False")
print("Git push performed: False")
print("New training: False")
print("New inference: False")
print("Manifest:", manifest_path)

print("\nSTEP 166C COMPLETE")
