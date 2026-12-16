import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict

import numpy as np

ROOT = Path("experiments/lora/results/phase4")

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()

audit_path = (
    ROOT / "lora_semantic_alignment_audit.json"
)

audit = json.loads(audit_path.read_text())

assert audit["status"] == (
    "semantic_alignment_complete"
)

for filename, expected in (
    audit["output_checksums"].items()
):
    assert sha256(Path(filename)) == expected

print("Source checksums: PASSED")

source = (
    ROOT / "lora_semantic_alignment_by_word.csv"
)

with source.open() as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 50400

CONDITIONS = [
    "low_freq_low_div",
    "low_freq_high_div",
    "high_freq_low_div",
    "high_freq_high_div"
]

METRICS = [
    "delta_related_alignment",
    "delta_meaning_alignment",
    "delta_reference_matched_alignment",
    "delta_meaning_matched_alignment",
    "delta_invented_matched_alignment",
    "delta_cosine_related",
    "delta_cosine_meaning",
    "delta_mean_control_cosine"
]

def numeric(value):
    if value is None or value == "":
        return None
    result = float(value)
    assert np.isfinite(result)
    return result

groups = defaultdict(list)

for row in rows:

    if row["model_condition"] == "BASE":
        continue

    row["layer"] = int(row["layer"])

    if row["layer"] < 20:
        continue

    for split in [
        "all_words",
        row["word_group"]
    ]:

        key = (
            row["model_condition"],
            split,
            row["probe_family"],
            row["pooling"],
            row["layer"]
        )

        groups[key].append(row)

assert len(groups) == 384

results = []

for key, group in sorted(groups.items()):

    condition, split, family, pooling, layer = key

    expected = {
        "all_words": 90,
        "discovery": 50,
        "specificity_control": 40
    }[split]

    assert len(group) == expected

    assert len({
        r["word"] for r in group
    }) == expected

    for metric in METRICS:

        values = [
            numeric(r[metric])
            for r in group
        ]

        values = np.array([
            v for v in values
            if v is not None
        ], dtype=np.float64)

        n = len(values)

        results.append({
            "model_condition": condition,
            "word_group": split,
            "probe_family": family,
            "pooling": pooling,
            "layer": layer,
            "metric": metric,
            "eligible_words": expected,
            "available_words": n,
            "coverage": n / expected,
            "mean": float(values.mean())
                if n else None,
            "median": float(np.median(values))
                if n else None,
            "sd": float(values.std(ddof=1))
                if n > 1 else None,
            "positive_words": int(
                np.sum(values > 0)
            ),
            "negative_words": int(
                np.sum(values < 0)
            ),
            "zero_words": int(
                np.sum(values == 0)
            ),
            "positive_fraction": float(
                np.mean(values > 0)
            ) if n else None
        })

assert len(results) == 3072

output = (
    ROOT / "lora_semantic_robustness.csv"
)

with output.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)

def select(condition, split, family,
           pooling, layer, metric):

    matches = [
        r for r in results
        if r["model_condition"] == condition
        and r["word_group"] == split
        and r["probe_family"] == family
        and r["pooling"] == pooling
        and r["layer"] == layer
        and r["metric"] == metric
    ]

    assert len(matches) == 1

    return matches[0]

def display(row):

    value = row["mean"]

    if value is None:
        return "N/A (0 words)"

    return (
        f"{value:+.6f}"
        f" | n={row['available_words']}"
        f" | positive="
        f"{row['positive_words']}"
    )

print("\nPRIMARY ALIGNMENT BY LAYER")
print("=" * 70)

for condition in CONDITIONS:

    print("\nMODEL:", condition)

    for layer in range(20, 28):

        row = select(
            condition,
            "all_words",
            "neutral",
            "last_target_token",
            layer,
            "delta_related_alignment"
        )

        print(
            "Layer", layer,
            "|", display(row)
        )

print("\nPOOLING AND CONTEXT ROBUSTNESS")
print("=" * 70)

for condition in CONDITIONS:

    print("\nMODEL:", condition)

    for layer in [21, 22, 23, 27]:

        print("\nLayer:", layer)

        for family in [
            "neutral",
            "contextual"
        ]:

            for pooling in [
                "last_target_token",
                "mean_target_tokens"
            ]:

                row = select(
                    condition,
                    "all_words",
                    family,
                    pooling,
                    layer,
                    "delta_related_alignment"
                )

                print(
                    family,
                    "|", pooling,
                    "|", display(row)
                )

print("\nDISCOVERY VS SPECIFICITY")
print("=" * 70)

for condition in CONDITIONS:

    print("\nMODEL:", condition)

    for layer in [21, 22, 23, 27]:

        for split in [
            "discovery",
            "specificity_control"
        ]:

            row = select(
                condition,
                split,
                "neutral",
                "last_target_token",
                layer,
                "delta_related_alignment"
            )

            print(
                "Layer", layer,
                "|", split,
                "|", display(row)
            )

print("\nREFERENCE AND TOKEN-LENGTH SENSITIVITY")
print("=" * 70)

for condition in CONDITIONS:

    print("\nMODEL:", condition)

    for layer in [21, 22, 23, 27]:

        print("\nLayer:", layer)

        for metric in METRICS[:5]:

            row = select(
                condition,
                "all_words",
                "neutral",
                "last_target_token",
                layer,
                metric
            )

            print(
                metric,
                "|", display(row)
            )

print("\nMATCHED-SUBSET COMPARISON")
print("=" * 70)

MATCHED_METRICS = {
    "delta_reference_matched_alignment":
        "delta_related_alignment",
    "delta_meaning_matched_alignment":
        "delta_meaning_alignment",
    "delta_invented_matched_alignment":
        "delta_related_alignment"
}

matched_results = []

for key, group in sorted(groups.items()):

    condition, split, family, pooling, layer = key

    for matched_metric, original_metric in (
        MATCHED_METRICS.items()
    ):

        pairs = []

        for row in group:

            matched = numeric(
                row[matched_metric]
            )

            original = numeric(
                row[original_metric]
            )

            if matched is not None:

                assert original is not None

                pairs.append(
                    (original, matched)
                )

        n = len(pairs)

        original_mean = (
            float(np.mean([
                p[0] for p in pairs
            ]))
            if n else None
        )

        matched_mean = (
            float(np.mean([
                p[1] for p in pairs
            ]))
            if n else None
        )

        matched_results.append({
            "model_condition": condition,
            "word_group": split,
            "probe_family": family,
            "pooling": pooling,
            "layer": layer,
            "matched_metric": matched_metric,
            "original_metric": original_metric,
            "matched_words": n,
            "original_mean_same_words":
                original_mean,
            "matched_mean": matched_mean,
            "difference": (
                matched_mean - original_mean
                if n else None
            )
        })

assert len(matched_results) == 1152

matched_path = (
    ROOT /
    "lora_semantic_matched_subset_comparison.csv"
)

with matched_path.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(matched_results[0])
    )

    writer.writeheader()
    writer.writerows(matched_results)

for row in matched_results:

    if (
        row["word_group"] == "all_words"
        and row["probe_family"] == "neutral"
        and row["pooling"] == "last_target_token"
        and row["layer"] in [21, 22, 27]
        and row["matched_metric"] ==
            "delta_reference_matched_alignment"
    ):

        print(
            row["model_condition"],
            "| Layer", row["layer"],
            "| Words:", row["matched_words"],
            "| Original:",
            row["original_mean_same_words"],
            "| Matched:",
            row["matched_mean"]
        )

print("\nREFERENCE VS CONTROL DECOMPOSITION")
print("=" * 70)

for condition in CONDITIONS:

    print("\nMODEL:", condition)

    for layer in [21, 22, 23, 27]:

        related = select(
            condition,
            "all_words",
            "neutral",
            "last_target_token",
            layer,
            "delta_cosine_related"
        )["mean"]

        control = select(
            condition,
            "all_words",
            "neutral",
            "last_target_token",
            layer,
            "delta_mean_control_cosine"
        )["mean"]

        alignment = select(
            condition,
            "all_words",
            "neutral",
            "last_target_token",
            layer,
            "delta_related_alignment"
        )["mean"]

        assert abs(
            related - control - alignment
        ) <= 1e-12

        print(
            "Layer", layer,
            "| Reference:", round(related, 6),
            "| Control:", round(control, 6),
            "| Net alignment:",
            round(alignment, 6)
        )

result_audit = {
    "step": 134,
    "source_word_records": len(rows),
    "adapter_conditions": 4,
    "adapted_layers": list(range(20, 28)),
    "robustness_groups": len(groups),
    "metrics_per_group": len(METRICS),
    "robustness_records": len(results),
    "matched_subset_records": len(matched_results),
    "aggregation_unit": "word",
    "statistical_tests_performed": False,
    "new_training_performed": False,
    "source_audit_sha256": sha256(audit_path),
    "output_checksums": {
        str(output): sha256(output),
        str(matched_path): sha256(matched_path)
    },
    "status": "robustness_analysis_complete"
}

result_path = (
    ROOT / "lora_semantic_robustness_audit.json"
)

result_path.write_text(
    json.dumps(result_audit, indent=2) + "\n"
)

print("\nFINAL VALIDATION")
print("=" * 70)

for key, value in result_audit.items():

    if key != "output_checksums":
        print(key, ":", value)

print("\nSaved:", output)
print("Saved:", matched_path)
print("Saved:", result_path)

print("STEP 134 COMPLETE")
