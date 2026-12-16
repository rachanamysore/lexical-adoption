from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path("experiments/lora")
PROTOCOL_DIR = ROOT / "protocols/phase5"
RESULT_DIR = ROOT / "results/phase5"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STEP 152 — SEMANTIC REPRESENTATION STATISTICS")
print("=" * 70)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# Verify frozen protocol

protocol_path = PROTOCOL_DIR / "lora_phase5_statistical_protocol.json"
checksum_path = PROTOCOL_DIR / "lora_phase5_statistical_protocol.sha256"

protocol_hash = sha256(protocol_path)

assert protocol_hash == checksum_path.read_text().split()[0]

protocol = json.loads(protocol_path.read_text())
methods = protocol["statistical_methods"]

B = methods["bootstrap_resamples"]
P = methods["permutation_resamples"]
SEED = methods["random_seed"]
ALPHA = methods["alpha"]

assert B == 10000
assert P == 10000
assert SEED == 42

family = next(
    f for f in protocol["comparison_families"]
    if f["family_id"] == "F08"
)

conditions = family["conditions"]
layers = list(range(20, 28))

assert family["expected_tests"] == 32
assert family["correction"] == "holm"
assert len(conditions) == 4

print("Frozen protocol checksum: PASSED")

# Verify source dataset

source = protocol["source_audit"]["semantic_alignment"]
source_path = Path(source["path"])

assert sha256(source_path) == source["sha256"]

df = pd.read_csv(source_path)

assert len(df) == 50400
assert df["word"].nunique() == 90

required = [
    "model_condition",
    "word",
    "word_group",
    "probe_family",
    "pooling",
    "layer",
    "delta_related_alignment",
    "delta_meaning_alignment",
    "delta_cosine_related",
    "delta_mean_control_cosine"
]

assert set(required).issubset(df.columns), df.columns.tolist()

keys = [
    "model_condition",
    "word",
    "probe_family",
    "pooling",
    "layer"
]

assert not df.duplicated(keys).any()

# Verify word populations

integrated_source = protocol["source_audit"]["integrated_dataset"]
integrated_path = Path(integrated_source["path"])

assert sha256(integrated_path) == integrated_source["sha256"]

integrated = pd.read_csv(integrated_path)

assert len(integrated) == 360
assert integrated["word"].nunique() == 90

all_words = set(integrated["word"])

discovery_words = set(
    integrated.loc[
        integrated["word_group"] == "discovery",
        "word"
    ]
)

specificity_words = set(
    integrated.loc[
        integrated["word_group"] == "specificity_control",
        "word"
    ]
)

assert len(discovery_words) == 50
assert len(specificity_words) == 40
assert not discovery_words.intersection(specificity_words)
assert discovery_words.union(specificity_words) == all_words

# Select primary representation analysis

selected = df[
    df["model_condition"].isin(conditions) &
    df["layer"].isin(layers) &
    (df["probe_family"] == "neutral") &
    (df["pooling"] == "last_target_token")
].copy()

assert len(selected) == 2880
assert selected["word"].nunique() == 90

metric = "delta_related_alignment"

assert np.isfinite(selected[metric]).all()

assert not selected.duplicated([
    "model_condition",
    "layer",
    "word"
]).any()

for condition in conditions:
    for layer in layers:

        subset = selected[
            (selected["model_condition"] == condition) &
            (selected["layer"] == layer)
        ]

        assert len(subset) == 90
        assert set(subset["word"]) == all_words

# Verify representation metric decomposition

assert np.allclose(
    selected["delta_cosine_related"] -
    selected["delta_mean_control_cosine"],
    selected["delta_related_alignment"],
    atol=1e-7,
    rtol=1e-6
)

print("Source checksum: PASSED")
print("Integrated dataset checksum: PASSED")
print("Source records:", len(df))
print("Primary analysis records:", len(selected))
print("Unique words:", len(all_words))
print("Discovery words:", len(discovery_words))
print("Specificity-control words:", len(specificity_words))
print("Matched word identities: PASSED")
print("Alignment metric reconstruction: PASSED")
print("Probe family: neutral")
print("Pooling: last_target_token")
print("Metric:", metric)

rng = np.random.default_rng(SEED)

def paired_statistics(values):

    x = np.asarray(values, dtype=np.float64)

    assert len(x) == 90
    assert np.isfinite(x).all()

    n = len(x)
    observed = float(x.mean())

    indices = rng.integers(
        0, n, size=(B, n)
    )

    bootstrap_means = x[indices].mean(axis=1)

    ci_low, ci_high = np.quantile(
        bootstrap_means,
        [0.025, 0.975]
    )

    signs = rng.choice(
        [-1.0, 1.0],
        size=(P, n)
    )

    null_means = (signs * x).mean(axis=1)

    extreme = int(
        (
            np.abs(null_means) >=
            abs(observed) - 1e-12
        ).sum()
    )

    p_value = (extreme + 1) / (P + 1)

    sd = float(x.std(ddof=1))

    return {
        "unique_words": n,
        "mean_effect": observed,
        "median_effect": float(np.median(x)),
        "standard_deviation": sd,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "paired_standardized_effect_dz": (
            observed / sd if sd > 0 else None
        ),
        "positive_words": int((x > 0).sum()),
        "negative_words": int((x < 0).sum()),
        "zero_difference_words": int((x == 0).sum()),
        "p_value_raw": p_value,
        "bootstrap_resamples": B,
        "permutation_resamples": P
    }

# F08: primary statistical analysis

results = []

for condition in conditions:
    for layer in layers:

        subset = selected[
            (selected["model_condition"] == condition) &
            (selected["layer"] == layer)
        ].sort_values("word")

        result = paired_statistics(subset[metric])

        results.append({
            "family_id": "F08",
            "model_condition": condition,
            "layer": layer,
            "probe_family": "neutral",
            "pooling": "last_target_token",
            "metric": metric,
            "mean_delta_cosine_related": float(
                subset["delta_cosine_related"].mean()
            ),
            "mean_delta_control_cosine": float(
                subset["delta_mean_control_cosine"].mean()
            ),
            "mean_delta_meaning_alignment": float(
                subset["delta_meaning_alignment"].mean()
            ),
            **result
        })

stats = pd.DataFrame(results)

assert len(stats) == 32

# Holm correction across all F08 tests

reject, adjusted, _, _ = multipletests(
    stats["p_value_raw"],
    alpha=ALPHA,
    method="holm"
)

stats["p_value_holm"] = adjusted
stats["significant_holm"] = reject

stats["interpretation"] = np.select(
    [
        stats["significant_holm"] &
        (stats["mean_effect"] > 0),

        stats["significant_holm"] &
        (stats["mean_effect"] < 0)
    ],
    [
        "significant_positive_alignment_change",
        "significant_negative_alignment_change"
    ],
    default="not_statistically_significant"
)

stats["mean_effect_x1000"] = (
    stats["mean_effect"] * 1000
)

stats["ci95_low_x1000"] = (
    stats["ci95_low"] * 1000
)

stats["ci95_high_x1000"] = (
    stats["ci95_high"] * 1000
)

stats["positive_significant"] = (
    stats["significant_holm"] &
    (stats["mean_effect"] > 0)
)

stats["negative_significant"] = (
    stats["significant_holm"] &
    (stats["mean_effect"] < 0)
)

# Descriptive layer summary

summary = (
    stats.groupby("layer", as_index=False)
    .agg(
        conditions=("model_condition", "size"),
        mean_alignment_change=("mean_effect", "mean"),
        significant_conditions=("significant_holm", "sum"),
        positive_significant_conditions=(
            "positive_significant", "sum"
        ),
        negative_significant_conditions=(
            "negative_significant", "sum"
        )
    )
)

assert len(summary) == 8

# Descriptive discovery versus specificity comparison

group_summary = (
    selected.groupby(
        ["model_condition", "layer", "word_group"],
        as_index=False
    )
    .agg(
        unique_words=("word", "nunique"),
        mean_delta_related_alignment=(
            "delta_related_alignment", "mean"
        ),
        mean_delta_meaning_alignment=(
            "delta_meaning_alignment", "mean"
        )
    )
)

assert len(group_summary) == 64

# Descriptive probe-family and pooling sensitivity

sensitivity = df[
    df["model_condition"].isin(conditions) &
    df["layer"].isin(layers)
].copy()

assert len(sensitivity) == 11520

assert set(sensitivity["probe_family"]) == {
    "neutral",
    "contextual"
}

assert set(sensitivity["pooling"]) == {
    "last_target_token",
    "mean_target_tokens"
}

sensitivity_summary = (
    sensitivity.groupby(
        [
            "model_condition",
            "layer",
            "probe_family",
            "pooling"
        ],
        as_index=False
    )
    .agg(
        unique_words=("word", "nunique"),
        mean_delta_related_alignment=(
            "delta_related_alignment", "mean"
        ),
        mean_delta_meaning_alignment=(
            "delta_meaning_alignment", "mean"
        ),
        mean_delta_cosine_related=(
            "delta_cosine_related", "mean"
        ),
        mean_delta_control_cosine=(
            "delta_mean_control_cosine", "mean"
        )
    )
)

assert len(sensitivity_summary) == 128
assert (sensitivity_summary["unique_words"] == 90).all()

# Identify descriptive peak layer per condition

peak_rows = stats.loc[
    stats.groupby("model_condition")[
        "mean_effect"
    ].idxmax()
].copy()

peak_summary = peak_rows[[
    "model_condition",
    "layer",
    "mean_effect",
    "ci95_low",
    "ci95_high",
    "p_value_holm",
    "significant_holm"
]].rename(
    columns={"layer": "descriptive_peak_layer"}
)

assert len(peak_summary) == 4

# Save outputs

outputs = {
    "lora_semantic_representation_word_effects.csv":
        selected,
    "lora_semantic_representation_statistics.csv":
        stats,
    "lora_semantic_representation_statistical_summary.csv":
        summary,
    "lora_semantic_representation_word_group_summary.csv":
        group_summary,
    "lora_semantic_representation_sensitivity_summary.csv":
        sensitivity_summary,
    "lora_semantic_representation_peak_layers.csv":
        peak_summary
}

checksums = {}

for filename, table in outputs.items():

    path = RESULT_DIR / filename
    table.to_csv(path, index=False)
    checksums[str(path)] = sha256(path)

positive_significant = int(
    stats["positive_significant"].sum()
)

negative_significant = int(
    stats["negative_significant"].sum()
)

audit = {
    "step": 152,
    "protocol_sha256": protocol_hash,
    "source_sha256": source["sha256"],
    "integrated_source_sha256": integrated_source["sha256"],
    "source_records": len(df),
    "primary_analysis_records": len(selected),
    "unique_words": 90,
    "discovery_words": 50,
    "specificity_words": 40,
    "aggregation_unit": "word",
    "primary_probe_family": "neutral",
    "primary_pooling": "last_target_token",
    "primary_metric": metric,
    "adapted_layers": layers,
    "bootstrap_resamples": B,
    "permutation_resamples": P,
    "random_seed": SEED,
    "confidence_level": 0.95,
    "families": {
        "F08": {
            "tests": 32,
            "significant": int(
                stats["significant_holm"].sum()
            ),
            "positive_significant": positive_significant,
            "negative_significant": negative_significant,
            "correction": "holm"
        }
    },
    "descriptive_analyses": {
        "word_group_comparisons": len(group_summary),
        "probe_pooling_comparisons": len(sensitivity_summary),
        "peak_layer_records": len(peak_summary),
        "additional_statistical_tests": 0
    },
    "output_checksums": checksums,
    "new_training_performed": False,
    "status": "semantic_representation_statistics_complete"
}

audit_path = (
    RESULT_DIR /
    "lora_semantic_representation_statistics_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

print("\n" + "=" * 70)
print("F08 — SEMANTIC REPRESENTATION STATISTICAL RESULTS")
print("=" * 70)

columns = [
    "model_condition",
    "layer",
    "mean_effect_x1000",
    "ci95_low_x1000",
    "ci95_high_x1000",
    "paired_standardized_effect_dz",
    "p_value_raw",
    "p_value_holm",
    "significant_holm",
    "interpretation"
]

print(
    stats[columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n" + "=" * 70)
print("LAYER SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\n" + "=" * 70)
print("DESCRIPTIVE PEAK LAYERS")
print("=" * 70)

print(peak_summary.to_string(index=False))

print("\n" + "=" * 70)
print("LAYER 22 — ALIGNMENT DECOMPOSITION")
print("=" * 70)

print(
    stats.loc[
        stats["layer"] == 22,
        [
            "model_condition",
            "mean_delta_cosine_related",
            "mean_delta_control_cosine",
            "mean_effect",
            "mean_delta_meaning_alignment",
            "p_value_holm"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 70)
print("LAYER 22 — PROBE AND POOLING SENSITIVITY")
print("=" * 70)

print(
    sensitivity_summary[
        sensitivity_summary["layer"] == 22
    ].to_string(index=False)
)

print("\nOUTPUT FILES")

for path in checksums:
    print(path)

print(audit_path)

print("\nFINAL VALIDATION")
print("=" * 70)
print("Protocol checksum: PASSED")
print("Source checksum: PASSED")
print("Integrated dataset checksum: PASSED")
print("Source records: 50400/50400")
print("Primary analysis records: 2880/2880")
print("Unique words: 90/90")
print("Adapted layers: 8/8")
print("F08 tests completed: 32/32")
print("F08 significant tests:",
      audit["families"]["F08"]["significant"])
print("Significant positive alignment changes:",
      positive_significant)
print("Significant negative alignment changes:",
      negative_significant)
print("Word-group comparisons: 64/64")
print("Probe and pooling comparisons: 128/128")
print("Descriptive peak layers: 4/4")
print("Holm correction: APPLIED")
print("Bootstrap resamples:", B)
print("Permutation resamples:", P)
print("New training performed: False")
print("STEP 152 COMPLETE")
