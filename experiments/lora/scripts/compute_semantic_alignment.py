import json
import csv
import hashlib
import time
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np

ROOT = Path("experiments/lora/results/phase4")
STATES = ROOT / "hidden_states"

started = time.time()

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()

audit = json.loads(
    (ROOT / "lora_hidden_state_extraction_audit.json")
    .read_text()
)

assert audit["status"] == "full_extraction_complete"
assert audit["model_probe_combinations"] == 13500

metadata_path = STATES / "probe_metadata.jsonl"

assert sha256(metadata_path) == (
    audit["probe_metadata_sha256"]
)

metadata = [
    json.loads(line)
    for line in metadata_path.read_text().splitlines()
    if line.strip()
]

assert len(metadata) == 2700

assert sorted(
    r["array_index"] for r in metadata
) == list(range(2700))

groups = defaultdict(dict)

for row in metadata:

    key = (
        row["word"],
        row["probe_family"],
        row["template_id"]
    )

    assert row["variant"] not in groups[key]

    groups[key][row["variant"]] = row

assert len(groups) == 450

VARIANTS = [
    "invented_word",
    "assigned_meaning",
    "related_expression",
    "unrelated_control_1",
    "unrelated_control_2",
    "unrelated_control_3"
]

for group in groups.values():
    assert set(group) == set(VARIANTS)

conditions = audit["model_conditions"]

assert len(conditions) == 5
assert conditions[0] == "BASE"

POOLINGS = {
    "last_target_token": "last_target",
    "mean_target_tokens": "mean_target"
}

model_audits = {
    r["model_condition"]: r
    for r in audit["model_results"]
}

def cosine(a, b):

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    numerator = np.sum(a * b, axis=-1)

    denominator = (
        np.linalg.norm(a, axis=-1)
        * np.linalg.norm(b, axis=-1)
    )

    assert np.all(denominator > 0)

    result = numerator / denominator

    assert np.isfinite(result).all()
    assert np.all(np.abs(result) <= 1.00000001)

    return np.clip(result, -1.0, 1.0)

records = []
base_lookup = {}

cosine_count = 0
early_checks = 0
maximum_early_difference = 0.0

print("LAYER-WISE SEMANTIC ALIGNMENT")
print("=" * 70)

for condition in conditions:

    print("\nMODEL:", condition, flush=True)

    condition_audit = model_audits[condition]

    for pooling, suffix in POOLINGS.items():

        path = STATES / f"{condition}_{suffix}.npy"

        hash_key = (
            "last_sha256"
            if pooling == "last_target_token"
            else "mean_sha256"
        )

        assert sha256(path) == condition_audit[hash_key]

        array = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False
        )

        assert array.shape == (2700, 28, 1536)
        assert array.dtype == np.float32

        print("Pooling:", pooling, flush=True)

        for key, group in sorted(groups.items()):

            word, family, template = key

            invented = group["invented_word"]

            invented_vector = array[
                invented["array_index"]
            ]

            similarities = {}

            for variant in VARIANTS[1:]:

                target = group[variant]

                similarities[variant] = cosine(
                    invented_vector,
                    array[target["array_index"]]
                )

                cosine_count += 28

            controls = np.stack([
                similarities[f"unrelated_control_{i}"]
                for i in range(1, 4)
            ])

            control_mean = controls.mean(axis=0)

            related_alignment = (
                similarities["related_expression"]
                - control_mean
            )

            meaning_alignment = (
                similarities["assigned_meaning"]
                - control_mean
            )

            invented_length = (
                invented["target_token_count"]
            )

            reference_length = group[
                "related_expression"
            ]["target_token_count"]

            meaning_length = group[
                "assigned_meaning"
            ]["target_token_count"]

            control_lengths = [
                group[f"unrelated_control_{i}"][
                    "target_token_count"
                ]
                for i in range(1, 4)
            ]

            reference_matched = [
                i for i, length in enumerate(
                    control_lengths
                )
                if length == reference_length
            ]

            meaning_matched = [
                i for i, length in enumerate(
                    control_lengths
                )
                if length == meaning_length
            ]

            invented_matched = [
                i for i, length in enumerate(
                    control_lengths
                )
                if length == invented_length
            ]

            for layer in range(28):

                row = {
                    "model_condition": condition,
                    "word": word,
                    "meaning": invented["meaning"],
                    "word_group": invented["word_group"],
                    "probe_family": family,
                    "template_id": template,
                    "pooling": pooling,
                    "layer": layer,
                    "adapted_layer": layer >= 20,
                    "invented_token_count":
                        invented_length,
                    "reference_token_count":
                        reference_length,
                    "meaning_token_count":
                        meaning_length,
                    "control_1_token_count":
                        control_lengths[0],
                    "control_2_token_count":
                        control_lengths[1],
                    "control_3_token_count":
                        control_lengths[2],
                    "related_expression":
                        group["related_expression"][
                            "target_expression"
                        ],
                    "control_1":
                        group["unrelated_control_1"][
                            "target_expression"
                        ],
                    "control_2":
                        group["unrelated_control_2"][
                            "target_expression"
                        ],
                    "control_3":
                        group["unrelated_control_3"][
                            "target_expression"
                        ],
                    "cosine_related": float(
                        similarities[
                            "related_expression"
                        ][layer]
                    ),
                    "cosine_meaning": float(
                        similarities[
                            "assigned_meaning"
                        ][layer]
                    ),
                    "cosine_control_1":
                        float(controls[0, layer]),
                    "cosine_control_2":
                        float(controls[1, layer]),
                    "cosine_control_3":
                        float(controls[2, layer]),
                    "mean_control_cosine":
                        float(control_mean[layer]),
                    "related_alignment":
                        float(related_alignment[layer]),
                    "meaning_alignment":
                        float(meaning_alignment[layer]),
                    "reference_matched_controls":
                        len(reference_matched),
                    "meaning_matched_controls":
                        len(meaning_matched),
                    "invented_matched_controls":
                        len(invented_matched)
                }

                row["reference_matched_alignment"] = (
                    float(
                        similarities[
                            "related_expression"
                        ][layer]
                        - controls[
                            reference_matched, layer
                        ].mean()
                    )
                    if reference_matched else None
                )

                row["meaning_matched_alignment"] = (
                    float(
                        similarities[
                            "assigned_meaning"
                        ][layer]
                        - controls[
                            meaning_matched, layer
                        ].mean()
                    )
                    if meaning_matched else None
                )

                row["invented_matched_alignment"] = (
                    float(
                        similarities[
                            "related_expression"
                        ][layer]
                        - controls[
                            invented_matched, layer
                        ].mean()
                    )
                    if invented_matched else None
                )

                lookup_key = (
                    word,
                    family,
                    template,
                    pooling,
                    layer
                )

                metrics = [
                    "related_alignment",
                    "meaning_alignment",
                    "reference_matched_alignment",
                    "meaning_matched_alignment",
                    "invented_matched_alignment",
                    "cosine_related",
                    "cosine_meaning",
                    "mean_control_cosine"
                ]

                if condition == "BASE":

                    base_lookup[lookup_key] = {
                        metric: row[metric]
                        for metric in metrics
                    }

                    baseline = base_lookup[lookup_key]

                else:

                    baseline = base_lookup[lookup_key]

                for metric in metrics:

                    value = row[metric]
                    base_value = baseline[metric]

                    row[f"base_{metric}"] = base_value

                    row[f"delta_{metric}"] = (
                        value - base_value
                        if value is not None
                        and base_value is not None
                        else None
                    )

                if condition != "BASE" and layer < 20:

                    difference = max(
                        abs(row[f"delta_{metric}"])
                        for metric in metrics
                        if row[f"delta_{metric}"]
                        is not None
                    )

                    assert difference <= 1e-7

                    maximum_early_difference = max(
                        maximum_early_difference,
                        difference
                    )

                    early_checks += 1

                records.append(row)

        del array

    print("Condition complete", flush=True)

assert len(records) == 126000
assert cosine_count == 630000
assert len(base_lookup) == 25200
assert early_checks == 72000

assert len({
    (
        r["model_condition"],
        r["word"],
        r["probe_family"],
        r["template_id"],
        r["pooling"],
        r["layer"]
    )
    for r in records
}) == 126000

for row in records:

    assert abs(
        row["related_alignment"]
        - (
            row["cosine_related"]
            - row["mean_control_cosine"]
        )
    ) <= 1e-12

    assert abs(
        row["delta_related_alignment"]
        - (
            row["delta_cosine_related"]
            - row["delta_mean_control_cosine"]
        )
    ) <= 1e-12

    if row["model_condition"] == "BASE":

        assert row["delta_related_alignment"] == 0
        assert row["delta_meaning_alignment"] == 0

output = ROOT / "lora_semantic_alignment_scores.jsonl"

with output.open("w") as f:

    for row in records:

        f.write(
            json.dumps(
                row,
                ensure_ascii=False,
                allow_nan=False
            ) + "\n"
        )

# Aggregate templates within each word first.
# Words, rather than individual templates,
# are the descriptive aggregation units.

word_groups = defaultdict(list)

for row in records:

    key = (
        row["model_condition"],
        row["word"],
        row["word_group"],
        row["probe_family"],
        row["pooling"],
        row["layer"]
    )

    word_groups[key].append(row)

word_records = []

summary_metrics = [
    "cosine_related",
    "cosine_meaning",
    "mean_control_cosine",
    "related_alignment",
    "meaning_alignment",
    "delta_related_alignment",
    "delta_meaning_alignment",
    "delta_cosine_related",
    "delta_cosine_meaning",
    "delta_mean_control_cosine",
    "delta_reference_matched_alignment",
    "delta_meaning_matched_alignment",
    "delta_invented_matched_alignment"
]

for key, group in sorted(word_groups.items()):

    condition, word, word_group, family, pooling, layer = key

    expected_templates = (
        3 if family == "neutral" else 2
    )

    assert len(group) == expected_templates

    row = {
        "model_condition": condition,
        "word": word,
        "word_group": word_group,
        "probe_family": family,
        "pooling": pooling,
        "layer": layer,
        "template_count": len(group)
    }

    for metric in summary_metrics:

        values = [
            r[metric] for r in group
            if r[metric] is not None
        ]

        row[metric] = (
            float(np.mean(values))
            if values else None
        )

        row[f"{metric}_template_count"] = len(values)

    word_records.append(row)

assert len(word_records) == 50400

word_path = ROOT / "lora_semantic_alignment_by_word.csv"

with word_path.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(word_records[0])
    )

    writer.writeheader()
    writer.writerows(word_records)

summary_groups = defaultdict(list)

for row in word_records:

    for split in ["all_words", row["word_group"]]:

        key = (
            row["model_condition"],
            split,
            row["probe_family"],
            row["pooling"],
            row["layer"]
        )

        summary_groups[key].append(row)

summary = []

for key, group in sorted(summary_groups.items()):

    condition, split, family, pooling, layer = key

    expected_words = {
        "all_words": 90,
        "discovery": 50,
        "specificity_control": 40
    }[split]

    assert len(group) == expected_words

    row = {
        "model_condition": condition,
        "word_group": split,
        "probe_family": family,
        "pooling": pooling,
        "layer": layer,
        "unique_words": len(group)
    }

    for metric in summary_metrics:

        values = np.array([
            r[metric] for r in group
            if r[metric] is not None
        ], dtype=np.float64)

        row[f"{metric}_n"] = len(values)

        row[f"mean_{metric}"] = (
            float(values.mean())
            if len(values) else None
        )

        row[f"sd_{metric}"] = (
            float(values.std(ddof=1))
            if len(values) > 1 else None
        )

    summary.append(row)

assert len(summary) == 1680

summary_path = (
    ROOT / "lora_semantic_alignment_summary.csv"
)

with summary_path.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(summary[0])
    )

    writer.writeheader()
    writer.writerows(summary)

print("\nPRIMARY SEMANTIC ALIGNMENT RESULTS")
print("=" * 70)

for condition in conditions:

    print("\nMODEL:", condition)

    selected = [
        r for r in summary
        if r["model_condition"] == condition
        and r["word_group"] == "all_words"
        and r["probe_family"] == "neutral"
        and r["pooling"] == "last_target_token"
    ]

    assert len(selected) == 28

    for row in selected:

        if row["layer"] in [
            0, 10, 19, 20, 21, 22,
            23, 24, 25, 26, 27
        ]:

            print(
                "Layer", row["layer"],
                "| Related cosine:",
                round(row["mean_cosine_related"], 6),
                "| Control cosine:",
                round(row["mean_mean_control_cosine"], 6),
                "| Alignment:",
                round(row["mean_related_alignment"], 6),
                "| Delta vs BASE:",
                round(
                    row["mean_delta_related_alignment"],
                    6
                )
            )

print("\nTOKEN-LENGTH SENSITIVITY COVERAGE")

for family in ["neutral", "contextual"]:

    subset = [
        r for r in word_records
        if r["model_condition"] == "BASE"
        and r["probe_family"] == family
        and r["pooling"] == "last_target_token"
        and r["layer"] == 27
    ]

    assert len(subset) == 90

    print("\nFamily:", family)

    for metric in [
        "delta_reference_matched_alignment",
        "delta_meaning_matched_alignment",
        "delta_invented_matched_alignment"
    ]:

        count = sum(
            r[metric] is not None
            for r in subset
        )

        print(metric, ":", count, "/ 90 words")

result_audit = {
    "step": 133,
    "model_conditions": conditions,
    "matched_probe_groups": 450,
    "layers": 28,
    "pooling_methods": list(POOLINGS),
    "cosine_comparisons": cosine_count,
    "alignment_records": len(records),
    "base_alignment_records": len(base_lookup),
    "adapter_alignment_records": sum(
        r["model_condition"] != "BASE"
        for r in records
    ),
    "word_level_records": len(word_records),
    "summary_records": len(summary),
    "early_layer_checks": early_checks,
    "maximum_early_layer_difference":
        maximum_early_difference,
    "primary_probe_family": "neutral",
    "primary_pooling": "last_target_token",
    "primary_reference": "related_expression",
    "aggregation_unit": "word",
    "token_length_sensitivity_metrics": True,
    "source_extraction_audit_sha256": sha256(
        ROOT / "lora_hidden_state_extraction_audit.json"
    ),
    "output_checksums": {
        str(path): sha256(path)
        for path in [
            output,
            word_path,
            summary_path
        ]
    },
    "new_training_performed": False,
    "runtime_seconds": round(
        time.time() - started, 2
    ),
    "status": "semantic_alignment_complete"
}

audit_path = ROOT / "lora_semantic_alignment_audit.json"

audit_path.write_text(
    json.dumps(result_audit, indent=2) + "\n"
)

print("\nFINAL VALIDATION")
print("=" * 70)

for key, value in result_audit.items():

    if key != "output_checksums":
        print(key, ":", value)

print("\nSaved:", output)
print("Saved:", word_path)
print("Saved:", summary_path)
print("Saved:", audit_path)

print("STEP 133 COMPLETE")
