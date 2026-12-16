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
print("STEP 147 — LAYER ABLATION STATISTICAL ANALYSIS")
print("=" * 70)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# Verify frozen protocol

protocol_path = (
    PROTOCOL_DIR /
    "lora_phase5_statistical_protocol.json"
)

checksum_path = (
    PROTOCOL_DIR /
    "lora_phase5_statistical_protocol.sha256"
)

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

conditions = protocol["conditions"]

families = {
    f["family_id"]: f
    for f in protocol["comparison_families"]
}

assert families["F02"]["expected_tests"] == 32
assert families["F03"]["expected_tests"] == 4

print("Frozen protocol checksum: PASSED")

# Verify source

source = protocol["source_audit"]["layer_ablation"]
source_path = Path(source["path"])

assert sha256(source_path) == source["sha256"]

df = pd.read_json(source_path, lines=True)

assert len(df) == 2688
assert df["word"].nunique() == 50
assert set(df["model_condition"]) == set(conditions)

assert set(df["ablated_layer"]) == set(range(20, 28))

required = [
    "model_condition",
    "word",
    "ablated_layer",
    "original_eval_row_index",
    "target_token_count",
    "full_log_probability",
    "ablated_log_probability",
    "normalized_ablation_effect"
]

assert set(required).issubset(df.columns)
assert not df[required].isna().any().any()

assert not df.duplicated([
    "model_condition",
    "ablated_layer",
    "original_eval_row_index"
]).any()

assert (df["target_token_count"] > 0).all()

recomputed = (
    df["full_log_probability"] -
    df["ablated_log_probability"]
) / df["target_token_count"]

assert np.allclose(
    recomputed,
    df["normalized_ablation_effect"],
    atol=1e-7,
    rtol=1e-7
)

reference_cases = None

for condition in conditions:
    for layer in range(20, 28):

        subset = df[
            (df["model_condition"] == condition) &
            (df["ablated_layer"] == layer)
        ]

        assert len(subset) == 84
        assert subset["word"].nunique() == 50

        identities = set(zip(
            subset["original_eval_row_index"],
            subset["word"],
            subset["target_token_count"]
        ))

        if reference_cases is None:
            reference_cases = identities
        else:
            assert identities == reference_cases

print("Source checksum: PASSED")
print("Source records:", len(df))
print("Matched prefix cases: 84")
print("Unique words: 50")
print("Cross-layer case identities: PASSED")
print("Normalized effect verification: PASSED")

# Aggregate repeated prefixes within words

word_level = (
    df.groupby(
        ["model_condition", "ablated_layer", "word"],
        as_index=False
    )
    .agg(
        prefix_cases=("original_eval_row_index", "size"),
        mean_normalized_ablation_effect=(
            "normalized_ablation_effect", "mean"
        )
    )
)

assert len(word_level) == 1600

rng = np.random.default_rng(SEED)

def paired_statistics(values):

    x = np.asarray(values, dtype=np.float64)

    assert len(x) == 50
    assert np.isfinite(x).all()

    n = len(x)
    observed = float(x.mean())

    bootstrap_indices = rng.integers(
        0, n, size=(B, n)
    )

    bootstrap_means = x[bootstrap_indices].mean(axis=1)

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

    dz = observed / sd if sd > 0 else None

    return {
        "unique_words": n,
        "mean_effect": observed,
        "median_effect": float(np.median(x)),
        "standard_deviation": sd,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "paired_standardized_effect_dz": dz,
        "positive_words": int((x > 0).sum()),
        "negative_words": int((x < 0).sum()),
        "zero_difference_words": int((x == 0).sum()),
        "p_value_raw": p_value,
        "bootstrap_resamples": B,
        "permutation_resamples": P
    }

# F02: individual layer effects

layer_results = []

for condition in conditions:
    for layer in range(20, 28):

        subset = word_level[
            (word_level["model_condition"] == condition) &
            (word_level["ablated_layer"] == layer)
        ].sort_values("word")

        result = paired_statistics(
            subset["mean_normalized_ablation_effect"]
        )

        layer_results.append({
            "family_id": "F02",
            "model_condition": condition,
            "ablated_layer": layer,
            **result
        })

layer_stats = pd.DataFrame(layer_results)

assert len(layer_stats) == 32

reject, adjusted, _, _ = multipletests(
    layer_stats["p_value_raw"],
    alpha=ALPHA,
    method="holm"
)

layer_stats["p_value_holm"] = adjusted
layer_stats["significant_holm"] = reject

# F03: layer 21 versus layer 24

comparison_results = []
comparison_words = []

for condition in conditions:

    subset = word_level[
        word_level["model_condition"] == condition
    ]

    pivot = subset.pivot(
        index="word",
        columns="ablated_layer",
        values="mean_normalized_ablation_effect"
    ).sort_index()

    assert len(pivot) == 50
    assert not pivot[[21, 24]].isna().any().any()

    difference = pivot[21] - pivot[24]

    result = paired_statistics(difference)

    comparison_results.append({
        "family_id": "F03",
        "model_condition": condition,
        "contrast": "layer_21_minus_layer_24",
        "layer_21_mean": float(pivot[21].mean()),
        "layer_24_mean": float(pivot[24].mean()),
        **result
    })

    for word in pivot.index:

        comparison_words.append({
            "model_condition": condition,
            "word": word,
            "layer_21_effect": float(pivot.loc[word, 21]),
            "layer_24_effect": float(pivot.loc[word, 24]),
            "paired_difference": float(difference.loc[word])
        })

comparison_stats = pd.DataFrame(comparison_results)

assert len(comparison_stats) == 4

reject, adjusted, _, _ = multipletests(
    comparison_stats["p_value_raw"],
    alpha=ALPHA,
    method="holm"
)

comparison_stats["p_value_holm"] = adjusted
comparison_stats["significant_holm"] = reject

comparison_word_df = pd.DataFrame(comparison_words)

assert len(comparison_word_df) == 200

# Save outputs

outputs = {
    "lora_layer_word_effects.csv": word_level,
    "lora_layer_statistics.csv": layer_stats,
    "lora_layer_21_vs_24_word_contrasts.csv":
        comparison_word_df,
    "lora_layer_21_vs_24_statistics.csv":
        comparison_stats
}

checksums = {}

for filename, table in outputs.items():

    path = RESULT_DIR / filename

    table.to_csv(path, index=False)

    checksums[str(path)] = sha256(path)

audit = {
    "step": 147,
    "protocol_sha256": protocol_hash,
    "source_sha256": source["sha256"],
    "source_records": len(df),
    "unique_words": 50,
    "matched_prefix_cases": 84,
    "word_layer_condition_records": len(word_level),
    "aggregation_unit": "word",
    "effect_unit": "log_probability_per_target_token",
    "bootstrap_resamples": B,
    "permutation_resamples": P,
    "random_seed": SEED,
    "confidence_level": 0.95,
    "families": {
        "F02": {
            "tests": 32,
            "significant": int(
                layer_stats["significant_holm"].sum()
            ),
            "correction": "holm"
        },
        "F03": {
            "tests": 4,
            "significant": int(
                comparison_stats["significant_holm"].sum()
            ),
            "correction": "holm"
        }
    },
    "output_checksums": checksums,
    "new_training_performed": False,
    "status": "layer_statistics_complete"
}

audit_path = (
    RESULT_DIR /
    "lora_layer_statistics_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

# Display results

columns = [
    "model_condition",
    "ablated_layer",
    "mean_effect",
    "ci95_low",
    "ci95_high",
    "paired_standardized_effect_dz",
    "p_value_raw",
    "p_value_holm",
    "significant_holm"
]

print("\n" + "=" * 70)
print("F02 — INDIVIDUAL LAYER STATISTICS")
print("=" * 70)

print(
    layer_stats[columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n" + "=" * 70)
print("F03 — LAYER 21 VERSUS LAYER 24")
print("=" * 70)

print(
    comparison_stats[[
        "model_condition",
        "layer_21_mean",
        "layer_24_mean",
        "mean_effect",
        "ci95_low",
        "ci95_high",
        "paired_standardized_effect_dz",
        "p_value_holm",
        "significant_holm"
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nOUTPUT FILES")

for path in checksums:
    print(path)

print(audit_path)

print("\nFINAL VALIDATION")
print("=" * 70)
print("Protocol checksum: PASSED")
print("Source checksum: PASSED")
print("Matched prefix cases: 84/84")
print("Unique words: 50")
print("Word-layer-condition records: 1600")
print("F02 tests completed: 32/32")
print("F03 tests completed: 4/4")
print("Total tests completed: 36/36")
print("F02 significant tests:",
      audit["families"]["F02"]["significant"])
print("F03 significant tests:",
      audit["families"]["F03"]["significant"])
print("Holm correction: APPLIED SEPARATELY")
print("Bootstrap resamples:", B)
print("Permutation resamples:", P)
print("New training performed: False")
print("STEP 147 COMPLETE")
