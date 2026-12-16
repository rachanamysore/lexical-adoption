import csv
import json
import hashlib
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path("experiments/lora/results/phase4")

started = time.time()

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()

source = (
    ROOT / "lora_integrated_word_condition_dataset.csv"
)

source_audit = (
    ROOT / "lora_integrated_dataset_audit.json"
)

audit = json.loads(source_audit.read_text())

assert audit["status"] == "integrated_dataset_complete"

assert sha256(source) == audit["output_sha256"]

with source.open() as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 360
assert len(rows[0]) == 372

assert len({
    (r["model_condition"], r["word"])
    for r in rows
}) == 360

print("Integrated dataset integrity: PASSED")

CONDITIONS = [
    "low_freq_low_div",
    "low_freq_high_div",
    "high_freq_low_div",
    "high_freq_high_div"
]

SPLITS = [
    "all_words",
    "discovery",
    "specificity_control"
]

FAMILIES = [
    "neutral",
    "contextual"
]

POOLINGS = [
    "last_target_token",
    "mean_target_tokens"
]

METRICS = [
    "delta_related_alignment",
    "delta_meaning_alignment",
    "delta_reference_matched_alignment"
]

BEHAVIORAL = [
    "full_adapter_lexical_rate",
    "full_adapter_semantic_rate_preliminary"
]

for intervention in [
    "layer_21_disabled",
    "layer_24_disabled",
    "global_up_disabled",
    "global_gate_disabled"
]:

    BEHAVIORAL.extend([
        f"{intervention}_lexical_reduction",
        f"{intervention}_semantic_reduction_preliminary"
    ])

DISCOVERY = [
    "prefix_logprob_gain_per_token",
    "full_prefix_mean_token_logprob",
    "all_adapted_layers_up_proj_normalized_ablation",
    "all_adapted_layers_gate_proj_normalized_ablation",
    "layer_21_up_proj_normalized_ablation",
    "layer_21_gate_proj_normalized_ablation"
]

SPECIFICITY = []

for intervention in [
    "layer_21_disabled",
    "layer_24_disabled",
    "global_up_disabled",
    "global_gate_disabled"
]:

    SPECIFICITY.extend([
        f"specificity_{intervention}_lexical_specificity",
        f"specificity_{intervention}_invented_vs_english_specificity"
    ])

def numeric(value):

    if value is None or value == "":
        return None

    result = float(value)

    assert np.isfinite(result)

    return result

def correlations(x, y):

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    assert len(x) == len(y)

    if len(x) < 3:
        return None, None, "insufficient_pairs"

    if np.ptp(x) == 0:
        return None, None, "constant_predictor"

    if np.ptp(y) == 0:
        return None, None, "constant_outcome"

    pearson = float(
        np.corrcoef(x, y)[0, 1]
    )

    spearman = float(
        np.corrcoef(
            rankdata(x),
            rankdata(y)
        )[0, 1]
    )

    assert np.isfinite(pearson)
    assert np.isfinite(spearman)

    assert abs(pearson) <= 1.00000001
    assert abs(spearman) <= 1.00000001

    return pearson, spearman, "valid"

results = []

print("\nREPRESENTATION RELATIONSHIP ANALYSIS")
print("=" * 70)

for condition in CONDITIONS:

    print("\nMODEL:", condition, flush=True)

    for split in SPLITS:

        subset = [
            r for r in rows
            if r["model_condition"] == condition
            and (
                split == "all_words"
                or r["word_group"] == split
            )
        ]

        expected = {
            "all_words": 90,
            "discovery": 50,
            "specificity_control": 40
        }[split]

        assert len(subset) == expected

        assert len({
            r["word"] for r in subset
        }) == expected

        for family in FAMILIES:

            for pooling in POOLINGS:

                for layer in range(20, 28):

                    outcomes = list(BEHAVIORAL)

                    if split == "discovery":

                        outcomes.extend(DISCOVERY)

                        outcomes.append(
                            f"layer_{layer}_normalized_ablation"
                        )

                    if split == "specificity_control":

                        outcomes.extend(SPECIFICITY)

                    for metric in METRICS:

                        predictor = (
                            f"{family}_{pooling}_"
                            f"layer_{layer}_{metric}"
                        )

                        assert predictor in rows[0]

                        for outcome in outcomes:

                            assert outcome in rows[0]

                            pairs = []

                            for row in subset:

                                x = numeric(
                                    row[predictor]
                                )

                                y = numeric(
                                    row[outcome]
                                )

                                if x is not None and y is not None:

                                    pairs.append((x, y))

                            x = [p[0] for p in pairs]
                            y = [p[1] for p in pairs]

                            pearson, spearman, status = (
                                correlations(x, y)
                            )

                            results.append({
                                "model_condition": condition,
                                "word_group": split,
                                "probe_family": family,
                                "pooling": pooling,
                                "layer": layer,
                                "representation_metric": metric,
                                "outcome": outcome,
                                "eligible_words": expected,
                                "paired_words": len(pairs),
                                "missing_words":
                                    expected - len(pairs),
                                "pearson_r": pearson,
                                "spearman_rho": spearman,
                                "status": status
                            })

assert len(results) == 17280

assert len({
    (
        r["model_condition"],
        r["word_group"],
        r["probe_family"],
        r["pooling"],
        r["layer"],
        r["representation_metric"],
        r["outcome"]
    )
    for r in results
}) == len(results)

output = (
    ROOT / "lora_representation_relationships.csv"
)

with output.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)

def select(condition, split, layer, outcome):

    matches = [
        r for r in results
        if r["model_condition"] == condition
        and r["word_group"] == split
        and r["probe_family"] == "neutral"
        and r["pooling"] == "last_target_token"
        and r["layer"] == layer
        and r["representation_metric"] ==
            "delta_related_alignment"
        and r["outcome"] == outcome
    ]

    assert len(matches) == 1

    return matches[0]

def display(row):

    if row["status"] != "valid":

        return (
            f"{row['status']}"
            f" | n={row['paired_words']}"
        )

    return (
        f"Pearson={row['pearson_r']:+.6f}"
        f" | Spearman={row['spearman_rho']:+.6f}"
        f" | n={row['paired_words']}"
    )

print("\nREPRESENTATION VS LEXICAL ADOPTION")
print("=" * 70)

for condition in CONDITIONS:

    print("\nMODEL:", condition)

    for layer in range(20, 28):

        row = select(
            condition,
            "all_words",
            layer,
            "full_adapter_lexical_rate"
        )

        print("Layer", layer, "|", display(row))

print("\nREPRESENTATION VS SEMANTIC ADOPTION")
print("=" * 70)

for condition in CONDITIONS:

    print("\nMODEL:", condition)

    for layer in range(20, 28):

        row = select(
            condition,
            "all_words",
            layer,
            "full_adapter_semantic_rate_preliminary"
        )

        print("Layer", layer, "|", display(row))

print("\nREPRESENTATION VS SAME-LAYER ABLATION")
print("=" * 70)

for condition in CONDITIONS:

    print("\nMODEL:", condition)

    for layer in range(20, 28):

        row = select(
            condition,
            "discovery",
            layer,
            f"layer_{layer}_normalized_ablation"
        )

        print("Layer", layer, "|", display(row))

print("\nREPRESENTATION VS PREFIX PROBABILITY GAIN")
print("=" * 70)

for condition in CONDITIONS:

    print("\nMODEL:", condition)

    for layer in [21, 22, 23, 27]:

        row = select(
            condition,
            "discovery",
            layer,
            "prefix_logprob_gain_per_token"
        )

        print("Layer", layer, "|", display(row))

print("\nREPRESENTATION VS PROJECTION ABLATION")
print("=" * 70)

for condition in CONDITIONS:

    print("\nMODEL:", condition)

    for layer in [21, 22]:

        for outcome in [
            "all_adapted_layers_up_proj_normalized_ablation",
            "all_adapted_layers_gate_proj_normalized_ablation",
            "layer_21_up_proj_normalized_ablation",
            "layer_21_gate_proj_normalized_ablation"
        ]:

            row = select(
                condition,
                "discovery",
                layer,
                outcome
            )

            print(
                "Layer", layer,
                "|", outcome,
                "|", display(row)
            )

print("\nREPRESENTATION VS LEXICAL SPECIFICITY")
print("=" * 70)

for condition in CONDITIONS:

    print("\nMODEL:", condition)

    for layer in [21, 22]:

        for intervention in [
            "layer_21_disabled",
            "layer_24_disabled",
            "global_up_disabled",
            "global_gate_disabled"
        ]:

            row = select(
                condition,
                "specificity_control",
                layer,
                f"specificity_{intervention}_lexical_specificity"
            )

            print(
                "Layer", layer,
                "|", intervention,
                "|", display(row)
            )

print("\nREPRESENTATION VS ADOPTION REDUCTION")
print("=" * 70)

for condition in CONDITIONS:

    print("\nMODEL:", condition)

    for layer in [21, 22]:

        for intervention in [
            "layer_21_disabled",
            "layer_24_disabled",
            "global_up_disabled",
            "global_gate_disabled"
        ]:

            row = select(
                condition,
                "all_words",
                layer,
                f"{intervention}_lexical_reduction"
            )

            print(
                "Layer", layer,
                "|", intervention,
                "|", display(row)
            )

from collections import Counter

status_counts = dict(Counter(
    r["status"] for r in results
))

assert sum(status_counts.values()) == len(results)

result_audit = {
    "step": 137,
    "unique_words": 90,
    "source_records": 360,
    "adapter_conditions": CONDITIONS,
    "vocabulary_splits": SPLITS,
    "probe_families": FAMILIES,
    "pooling_methods": POOLINGS,
    "representation_layers": list(range(20, 28)),
    "representation_metrics": METRICS,
    "correlation_methods": [
        "pearson",
        "spearman"
    ],
    "relationship_records": len(results),
    "status_counts": status_counts,
    "valid_correlation_pairs":
        status_counts.get("valid", 0),
    "aggregation_unit": "word_within_adapter_condition",
    "missing_values_preserved": True,
    "inferential_tests_performed": False,
    "semantic_annotation_status":
        "mixed_existing_human_and_preliminary",
    "source_dataset_sha256": sha256(source),
    "source_audit_sha256": sha256(source_audit),
    "output_sha256": sha256(output),
    "new_training_performed": False,
    "runtime_seconds": round(
        time.time() - started, 2
    ),
    "status": "representation_relationships_complete"
}

audit_path = (
    ROOT / "lora_representation_relationships_audit.json"
)

audit_path.write_text(
    json.dumps(result_audit, indent=2) + "\n"
)

print("\nFINAL VALIDATION")
print("=" * 70)

for key, value in result_audit.items():
    print(key, ":", value)

print("\nSaved:", output)
print("Saved:", audit_path)

print("STEP 137 COMPLETE")
