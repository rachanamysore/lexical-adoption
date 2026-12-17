from pathlib import Path
from collections import Counter, defaultdict
import csv
import json
import hashlib

ROOT = Path.home() / "lexical-adoption-comparison"
REPO = Path.home() / "lexical-adoption"
REVIEW = ROOT / "data/semantic_review"
RESULTS = ROOT / "results"
PROTOCOLS = ROOT / "protocols"

LABELS = {"CORRECT", "INCORRECT", "AMBIGUOUS"}

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def write_jsonl(path, rows):
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def response_key(row):
    return (
        row["method"],
        row["model_condition"],
        row["comparison_prompt_id"]
    )

def case_key(row):
    return tuple(
        row[field]
        for field in ["word", "meaning", "context", "response"]
    )

print("=" * 75)
print("STEP 170C — MATCHED SEMANTIC ANNOTATION MERGE")
print("=" * 75)

prep_path = (
    PROTOCOLS / "matched_semantic_review_preparation_audit.json"
)

prep = json.loads(prep_path.read_text())

behavior_path = RESULTS / "matched_behavioral_scores.jsonl"

new_path = (
    REVIEW / "matched_semantic_preliminary_annotations.csv"
)

print("\nSOURCE CHECKSUM VALIDATION")

assert sha256(behavior_path) == prep["behavioral_source_sha256"]

for relative, expected in prep["output_checksums"].items():
    assert sha256(ROOT / relative) == expected, relative
    print(relative, "| PASSED")

for relative, expected in prep["source_annotation_checksums"].items():
    assert sha256(REPO / relative) == expected, relative
    print(relative, "| PASSED")

assert sha256(new_path) == (
    "c17f6ab1ae0681e57d5dc85e99d29dc34"
    "c81e8f2c01f899fc0d7201da6298078"
)

print("Behavioral source: PASSED")
print("New annotations: PASSED")

behavior = read_jsonl(behavior_path)

cases = read_jsonl(
    REVIEW / "matched_semantic_unique_cases.jsonl"
)

mapping = read_jsonl(
    REVIEW / "matched_semantic_annotation_mapping.jsonl"
)

reused = read_jsonl(
    REVIEW / "matched_semantic_reused_annotations.jsonl"
)

new = read_csv(new_path)

blinded = read_csv(
    REVIEW / "matched_semantic_blinded_human_review.csv"
)

assert len(behavior) == 1620
assert len(cases) == 792
assert len(mapping) == 803
assert len(reused) == 134
assert len(new) == 658
assert len(blinded) == 729

case_lookup = {r["review_id"]: r for r in cases}
mapping_lookup = {response_key(r): r for r in mapping}

assert len(case_lookup) == 792
assert len(mapping_lookup) == 803
assert len({case_key(r) for r in cases}) == 792
assert len({response_key(r) for r in behavior}) == 1620

annotations = {}

print("\nINTEGRATING EXISTING ANNOTATIONS")

for row in reused:
    rid = row["review_id"]
    label = row["semantic_label"].strip().upper()
    annotation_type = row["annotation_type"]

    assert rid in case_lookup
    assert rid not in annotations
    assert label in LABELS
    assert annotation_type in {
        "human_recorded",
        "preliminary_ai"
    }

    annotations[rid] = {
        "review_id": rid,
        "semantic_label": label,
        "annotation_source": row["annotation_source"],
        "annotation_type": annotation_type,
        "original_review_id": row["original_review_id"],
        "human_verified": annotation_type == "human_recorded",
        "annotation_reason": None
    }

print("Reused annotations:", len(annotations))

print("\nINTEGRATING NEW PRELIMINARY ANNOTATIONS")

for row in new:
    rid = row["review_id"]

    assert rid in case_lookup
    assert rid not in annotations
    assert case_key(row) == case_key(case_lookup[rid])
    assert row["human_verified"].lower() == "false"

    label = row["ai_label"].strip().upper()

    assert label in LABELS
    assert row["ai_reason"].strip()

    annotations[rid] = {
        "review_id": rid,
        "semantic_label": label,
        "annotation_source": row["annotation_source"],
        "annotation_type": "preliminary_ai",
        "original_review_id": None,
        "human_verified": False,
        "annotation_reason": row["ai_reason"]
    }

assert len(annotations) == 792
assert set(annotations) == set(case_lookup)

assert Counter(r["ai_label"] for r in new) == {
    "CORRECT": 480,
    "AMBIGUOUS": 118,
    "INCORRECT": 60
}

case_distribution = Counter(
    r["annotation_type"]
    for r in annotations.values()
)

assert case_distribution == {
    "human_recorded": 63,
    "preliminary_ai": 729
}

pending_ids = {
    rid for rid, row in annotations.items()
    if not row["human_verified"]
}

assert len(pending_ids) == 729
assert {r["review_id"] for r in blinded} == pending_ids

for row in blinded:
    assert case_key(row) == case_key(
        case_lookup[row["review_id"]]
    )

print("Unique annotated cases:", len(annotations))
print("Annotation distribution:", dict(case_distribution))
print("Pending human review:", len(pending_ids))

print("\nMERGING ALL BEHAVIORAL RESPONSES")

merged = []
used_mapping = set()

for row in behavior:
    key = response_key(row)
    out = dict(row)

    assert isinstance(row["adopted"], bool)

    if row["adopted"]:
        assert key in mapping_lookup, key

        mapped = mapping_lookup[key]
        rid = mapped["review_id"]

        assert rid in annotations
        assert mapped["word"] == row["word"]
        assert mapped["context"] == row["context"]
        assert case_key(row) == case_key(case_lookup[rid])

        ann = annotations[rid]

        if mapped["annotation_type"] == "unlabeled":
            assert ann["annotation_type"] == "preliminary_ai"
        else:
            assert mapped["annotation_type"] == ann["annotation_type"]

        label = ann["semantic_label"]

        out.update({
            "semantic_review_id": rid,
            "semantic_label": label,
            "semantic_annotation_source": ann["annotation_source"],
            "semantic_annotation_type": ann["annotation_type"],
            "semantic_original_review_id": ann["original_review_id"],
            "semantic_human_verified": ann["human_verified"],
            "semantic_annotation_reason": ann["annotation_reason"],
            "semantic_adopted": label == "CORRECT",
            "semantic_adopted_inclusive": label in {
                "CORRECT", "AMBIGUOUS"
            }
        })

        used_mapping.add(key)

    else:
        assert key not in mapping_lookup

        out.update({
            "semantic_review_id": None,
            "semantic_label": None,
            "semantic_annotation_source": "not_applicable",
            "semantic_annotation_type": "not_applicable",
            "semantic_original_review_id": None,
            "semantic_human_verified": None,
            "semantic_annotation_reason": None,
            "semantic_adopted": False,
            "semantic_adopted_inclusive": False
        })

    merged.append(out)

assert used_mapping == set(mapping_lookup)
assert len(merged) == 1620
assert sum(r["adopted"] for r in merged) == 803

response_distribution = Counter(
    r["semantic_annotation_type"]
    for r in merged
)

assert response_distribution == {
    "human_recorded": 63,
    "preliminary_ai": 740,
    "not_applicable": 817
}

assert all(
    r["semantic_label"] in LABELS
    for r in merged if r["adopted"]
)

assert all(
    not r["semantic_adopted"]
    for r in merged if not r["adopted"]
)

assert all(
    r["semantic_adopted"] == (
        r["semantic_label"] == "CORRECT"
    )
    for r in merged
)

for original, updated in zip(behavior, merged):
    for field, value in original.items():
        if field != "semantic_label":
            assert updated[field] == value, field

print("Behavioral responses:", len(merged))
print("Lexically adopted:", sum(r["adopted"] for r in merged))
print("Mapped adopted responses:", len(used_mapping))
print("Unmatched adopted responses: 0")
print("Original behavioral fields preserved: PASSED")
print("Response annotation distribution:", dict(response_distribution))

print("\nGENERATING SEMANTIC SUMMARIES")

def summarize(rows, method, condition, context):
    total = len(rows)
    adopted = sum(r["adopted"] for r in rows)

    correct = sum(
        r["semantic_label"] == "CORRECT"
        for r in rows
    )

    incorrect = sum(
        r["semantic_label"] == "INCORRECT"
        for r in rows
    )

    ambiguous = sum(
        r["semantic_label"] == "AMBIGUOUS"
        for r in rows
    )

    human = sum(
        r["semantic_annotation_type"] == "human_recorded"
        for r in rows
    )

    preliminary = sum(
        r["semantic_annotation_type"] == "preliminary_ai"
        for r in rows
    )

    assert correct + incorrect + ambiguous == adopted
    assert human + preliminary == adopted

    return {
        "method": method,
        "model_condition": condition,
        "context": context,
        "total_responses": total,
        "lexical_adoptions": adopted,
        "semantic_correct": correct,
        "semantic_incorrect": incorrect,
        "semantic_ambiguous": ambiguous,
        "human_recorded": human,
        "preliminary_ai": preliminary,
        "lexical_adoption_percent": 100 * adopted / total,
        "strict_semantic_adoption_percent": 100 * correct / total,
        "inclusive_semantic_adoption_percent": (
            100 * (correct + ambiguous) / total
        ),
        "conditional_semantic_precision_percent": (
            100 * correct / adopted if adopted else None
        )
    }

condition_groups = defaultdict(list)
context_groups = defaultdict(list)
method_groups = defaultdict(list)

for row in merged:
    method = row["method"]
    condition = row["model_condition"]
    context = row["context"]

    condition_groups[(method, condition)].append(row)
    context_groups[(method, condition, context)].append(row)
    method_groups[method].append(row)

assert len(condition_groups) == 9
assert len(context_groups) == 18

assert all(len(rows) == 180 for rows in condition_groups.values())
assert all(len(rows) == 90 for rows in context_groups.values())

condition_summary = [
    summarize(rows, method, condition, "ALL")
    for (method, condition), rows
    in sorted(condition_groups.items())
]

context_summary = [
    summarize(rows, method, condition, context)
    for (method, condition, context), rows
    in sorted(context_groups.items())
]

method_summary = [
    summarize(rows, method, "ALL", "ALL")
    for method, rows in sorted(method_groups.items())
]

for row in condition_summary:
    precision = row["conditional_semantic_precision_percent"]

    precision_text = (
        f"{precision:.2f}%"
        if precision is not None else "undefined"
    )

    print(
        row["method"],
        "|", row["model_condition"],
        "| lexical:",
        f'{row["lexical_adoption_percent"]:.2f}%',
        "| semantic:",
        f'{row["strict_semantic_adoption_percent"]:.2f}%',
        "| precision:", precision_text
    )

print("\nOVERALL METHOD SUMMARY")

for row in method_summary:
    print(json.dumps(row, indent=2))

print("\nSAVING MERGED ARTIFACTS")

merged_path = RESULTS / "matched_semantic_scores.jsonl"

annotation_path = (
    REVIEW / "matched_semantic_all_annotations.jsonl"
)

condition_path = (
    RESULTS / "matched_semantic_condition_summary.csv"
)

context_path = (
    RESULTS / "matched_semantic_context_summary.csv"
)

method_path = (
    RESULTS / "matched_semantic_method_summary.csv"
)

all_annotations = [
    {
        **case_lookup[rid],
        **annotations[rid]
    }
    for rid in sorted(annotations)
]

write_jsonl(merged_path, merged)
write_jsonl(annotation_path, all_annotations)
write_csv(condition_path, condition_summary)
write_csv(context_path, context_summary)
write_csv(method_path, method_summary)

assert read_jsonl(merged_path) == merged
assert read_jsonl(annotation_path) == all_annotations

outputs = [
    merged_path,
    annotation_path,
    condition_path,
    context_path,
    method_path
]

checksums = {
    str(path.relative_to(ROOT)): sha256(path)
    for path in outputs
}

for relative, checksum in checksums.items():
    print(relative, "|", checksum)

assert sha256(behavior_path) == prep["behavioral_source_sha256"]

for relative, expected in prep["output_checksums"].items():
    assert sha256(ROOT / relative) == expected

for relative, expected in prep["source_annotation_checksums"].items():
    assert sha256(REPO / relative) == expected

audit = {
    "step": "170C",
    "source_commit": prep["source_commit"],
    "preparation_audit_sha256": sha256(prep_path),
    "behavioral_source_sha256": sha256(behavior_path),
    "preliminary_annotations_sha256": sha256(new_path),
    "source_annotation_checksums": prep["source_annotation_checksums"],
    "total_responses": len(merged),
    "lexical_adoptions": sum(r["adopted"] for r in merged),
    "unique_semantic_cases": len(annotations),
    "duplicate_cases_consolidated": 11,
    "existing_human_cases": 63,
    "existing_preliminary_cases": 71,
    "new_preliminary_cases": 658,
    "pending_human_review_cases": 729,
    "pending_human_review_responses": 740,
    "case_annotation_distribution": dict(case_distribution),
    "response_annotation_distribution": dict(response_distribution),
    "unique_case_label_distribution": dict(Counter(
        r["semantic_label"] for r in annotations.values()
    )),
    "response_label_distribution": dict(Counter(
        r["semantic_label"] for r in merged if r["adopted"]
    )),
    "strict_semantic_adoptions": sum(
        r["semantic_adopted"] for r in merged
    ),
    "inclusive_semantic_adoptions": sum(
        r["semantic_adopted_inclusive"] for r in merged
    ),
    "unmatched_adopted_responses": 0,
    "condition_summary_rows": len(condition_summary),
    "context_summary_rows": len(context_summary),
    "method_summary_rows": len(method_summary),
    "semantic_annotation_status": "mixed_human_preliminary",
    "strict_semantic_definition": "CORRECT",
    "inclusive_semantic_definition": "CORRECT_or_AMBIGUOUS",
    "original_behavioral_fields_preserved": True,
    "output_checksums": checksums,
    "script_sha256": sha256(Path(__file__)),
    "new_training": False,
    "new_inference": False,
    "new_statistical_tests": False,
    "git_commit": False,
    "git_push": False,
    "status": "matched_semantic_annotation_merge_complete"
}

audit_path = (
    PROTOCOLS / "matched_semantic_merge_audit.json"
)

audit_path.write_text(json.dumps(audit, indent=2) + "\n")

print("\n" + "=" * 75)
print("FINAL VALIDATION")
print("=" * 75)

print("Total behavioral responses: 1620/1620")
print("Mapped lexical adoptions: 803/803")
print("Unique annotated cases: 792/792")
print("Human-recorded cases: 63")
print("Preliminary cases: 729")
print("Human-recorded responses: 63")
print("Preliminary responses: 740")
print("Non-adopted responses: 817")
print("Unmatched annotations: 0")
print("Original source checksums: PASSED")
print("Output files checksummed:", len(checksums))

print(
    "Strict semantic adoptions:",
    audit["strict_semantic_adoptions"]
)

print(
    "Inclusive semantic adoptions:",
    audit["inclusive_semantic_adoptions"]
)

print(
    "Response label distribution:",
    audit["response_label_distribution"]
)

print("New training: False")
print("New inference: False")
print("New statistical tests: False")
print("Git commit: False")
print("Git push: False")
print("Audit:", audit_path)

print("\nSTEP 170C COMPLETE")
