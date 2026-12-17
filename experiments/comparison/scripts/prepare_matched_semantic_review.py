from pathlib import Path
from collections import Counter, defaultdict
import subprocess
import hashlib
import json
import csv
import io
import random
import os

ROOT = Path(__file__).resolve().parents[1]

REPO = Path(os.environ.get(
    "SOURCE_REPO",
    str(Path.home() / "lexical-adoption")
))

DATA = ROOT / "data"
RESULTS = ROOT / "results"
PROTOCOLS = ROOT / "protocols"

REVIEW = DATA / "semantic_review"
REVIEW.mkdir(parents=True, exist_ok=True)

SOURCE = RESULTS / "matched_behavioral_scores.jsonl"

MANIFEST = json.loads(
    (PROTOCOLS / "matched_comparison_manifest.json").read_text()
)

AUDIT = json.loads(
    (PROTOCOLS / "matched_behavioral_generation_audit.json").read_text()
)

COMMIT = MANIFEST["source_commit"]

VALID = {
    "CORRECT",
    "INCORRECT",
    "AMBIGUOUS"
}

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(
                row, ensure_ascii=False
            ) + "\n")

def write_csv(path, rows, fields):

    with path.open("w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

def git_read(path):

    return subprocess.check_output([
        "git", "-C", str(REPO),
        "show", f"{COMMIT}:{path}"
    ])

def key(row):

    return (
        row["word"].strip().casefold(),
        row["meaning"].strip().casefold(),
        row["context"].strip().casefold(),
        row["response"]
    )

print("=" * 75)
print("STEP 170A — MATCHED SEMANTIC REVIEW PREPARATION")
print("=" * 75)

assert sha256(SOURCE) == AUDIT[
    "output_checksums"
][SOURCE.name]

rows = read_jsonl(SOURCE)

assert len(rows) == 1620

adopted = [
    r for r in rows
    if r["adopted"]
]

assert len(adopted) == 803

print("Behavioral source checksum: PASSED")
print("Total responses:", len(rows))
print("Lexically adopted responses:", len(adopted))

print(
    "Adopted responses by method:",
    dict(Counter(
        r["method"] for r in adopted
    ))
)

# Recover previous annotations with exact case matching.

P3 = "experiments/lora/results/phase3"

human_path = (
    f"{P3}/lora_generation_reused_annotations.csv"
)

preliminary_path = (
    f"{P3}/lora_generation_new_review.jsonl"
)

human_raw = git_read(human_path)

preliminary_raw = git_read(preliminary_path)

human = list(csv.DictReader(
    io.StringIO(human_raw.decode())
))

preliminary = [
    json.loads(line)
    for line in preliminary_raw.decode().splitlines()
    if line.strip()
]

assert len(human) == 134
assert len(preliminary) == 426

old_annotations = {}

for row in human:

    label = row["human_label"].strip().upper()

    assert label in VALID

    k = key(row)

    assert k not in old_annotations

    old_annotations[k] = {
        "semantic_label": label,
        "annotation_source": "existing_recorded_human_label",
        "original_review_id": row["review_id"],
        "annotation_type": "human_recorded"
    }

for row in preliminary:

    k = key(row)

    assert k not in old_annotations

    if row.get("human_verified") and row.get("human_label"):

        label = row["human_label"].strip().upper()

        source = "existing_human_verified_label"

        annotation_type = "human_recorded"

    else:

        label = row["ai_label"].strip().upper()

        source = "existing_ai_assisted_preliminary_label"

        annotation_type = "preliminary_ai"

    assert label in VALID

    old_annotations[k] = {
        "semantic_label": label,
        "annotation_source": source,
        "original_review_id": row["review_id"],
        "annotation_type": annotation_type
    }

assert len(old_annotations) == 560

print("\nExisting annotation pool:", len(old_annotations))

# Deduplicate semantic cases without exposing model condition.

groups = defaultdict(list)

for row in adopted:

    groups[key(row)].append(row)

cases = []
mapping = []
reused = []
pending_human = []
pending_preliminary = []

rng = random.Random(42)

ordered_keys = sorted(groups)

rng.shuffle(ordered_keys)

for index, k in enumerate(ordered_keys, 1):

    group = groups[k]

    first = group[0]

    review_id = f"COMP_{index:04d}"

    case = {
        "review_id": review_id,
        "word": first["word"],
        "meaning": first["meaning"],
        "context": first["context"],
        "response": first["response"]
    }

    cases.append(case)

    prior = old_annotations.get(k)

    annotation_type = (
        prior["annotation_type"]
        if prior
        else "unlabeled"
    )

    if prior:

        reused.append({
            "review_id": review_id,
            **prior
        })

    if annotation_type != "human_recorded":

        pending_human.append({
            **case,
            "human_label": "",
            "reviewer_notes": ""
        })

    if annotation_type == "unlabeled":

        pending_preliminary.append({
            **case,
            "ai_label": "",
            "ai_reason": ""
        })

    for row in group:

        mapping.append({
            "review_id": review_id,
            "method": row["method"],
            "model_condition": row["model_condition"],
            "comparison_prompt_id": (
                row["comparison_prompt_id"]
            ),
            "word": row["word"],
            "context": row["context"],
            "annotation_type": annotation_type
        })

assert len(mapping) == 803

assert len({
    (
        r["method"],
        r["model_condition"],
        r["comparison_prompt_id"]
    )
    for r in mapping
}) == 803

assert len(cases) == len(groups)

assert (
    len(reused) + len(pending_preliminary)
    == len(cases)
)

case_path = (
    REVIEW / "matched_semantic_unique_cases.jsonl"
)

mapping_path = (
    REVIEW / "matched_semantic_annotation_mapping.jsonl"
)

reused_path = (
    REVIEW / "matched_semantic_reused_annotations.jsonl"
)

human_review_path = (
    REVIEW / "matched_semantic_blinded_human_review.csv"
)

preliminary_review_path = (
    REVIEW / "matched_semantic_new_cases.csv"
)

write_jsonl(case_path, cases)

write_jsonl(mapping_path, mapping)

write_jsonl(reused_path, reused)

fields = [
    "review_id",
    "word",
    "meaning",
    "context",
    "response"
]

write_csv(
    human_review_path,
    pending_human,
    fields + ["human_label", "reviewer_notes"]
)

write_csv(
    preliminary_review_path,
    pending_preliminary,
    fields + ["ai_label", "ai_reason"]
)

case_distribution = Counter(
    row["annotation_type"]
    for row in reused
)

case_distribution["unlabeled"] = len(
    pending_preliminary
)

response_distribution = Counter(
    r["annotation_type"]
    for r in mapping
)

print("\n" + "=" * 75)
print("SEMANTIC ANNOTATION COVERAGE")
print("=" * 75)

print("Unique semantic cases:", len(cases))
print("Duplicate responses consolidated:", 803 - len(cases))

print("\nUNIQUE CASES")

for name, count in case_distribution.items():

    print(name, ":", count)

print("\nRESPONSE-LEVEL COVERAGE")

for name, count in response_distribution.items():

    print(name, ":", count)

outputs = [
    case_path,
    mapping_path,
    reused_path,
    human_review_path,
    preliminary_review_path
]

audit = {
    "step": "170A",
    "source_commit": COMMIT,
    "behavioral_source_sha256": sha256(SOURCE),
    "source_annotation_checksums": {
        human_path: hashlib.sha256(
            human_raw
        ).hexdigest(),
        preliminary_path: hashlib.sha256(
            preliminary_raw
        ).hexdigest()
    },
    "total_responses": 1620,
    "lexical_adoptions": 803,
    "unique_semantic_cases": len(cases),
    "duplicate_cases_consolidated": 803 - len(cases),
    "reused_annotations": len(reused),
    "case_annotation_distribution": dict(
        case_distribution
    ),
    "response_annotation_distribution": dict(
        response_distribution
    ),
    "new_cases_requiring_preliminary_annotation": (
        len(pending_preliminary)
    ),
    "cases_requiring_human_review": (
        len(pending_human)
    ),
    "output_checksums": {
        str(path.relative_to(ROOT)): sha256(path)
        for path in outputs
    },
    "script_sha256": sha256(Path(__file__)),
    "new_annotations_performed": False,
    "status": "matched_semantic_review_prepared"
}

audit_path = (
    PROTOCOLS / "matched_semantic_review_preparation_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

print("\n" + "=" * 75)
print("FINAL VALIDATION")
print("=" * 75)

print("Lexically adopted responses:", len(adopted))
print("Annotation mapping coverage: 803/803")
print("Unique semantic cases:", len(cases))
print("Existing annotations reused:", len(reused))
print("New preliminary cases:", len(pending_preliminary))
print("Human review pending:", len(pending_human))
print("New annotations performed: False")
print("New inference performed: False")
print("New training performed: False")
print("Original repository modified: False")
print("Git push performed: False")
print("\nNew review file:", preliminary_review_path)
print("Human review file:", human_review_path)
print("Audit:", audit_path)
print("\nSTEP 170A COMPLETE")
