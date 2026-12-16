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
print("STEP 148 — PROJECTION ABLATION STATISTICS")
print("=" * 70)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# Verify frozen statistical protocol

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

family = next(
    f for f in protocol["comparison_families"]
    if f["family_id"] == "F04"
)

conditions = family["conditions"]
scopes = family["scopes"]
projections = family["projections"]

assert family["expected_tests"] == 56

print("Frozen protocol checksum: PASSED")

# Verify source dataset

source = protocol["source_audit"]["projection_ablation"]

source_path = Path(source["path"])

assert sha256(source_path) == source["sha256"]

df = pd.read_json(source_path, lines=True)

assert len(df) == 4704
assert df["word"].nunique() == 50

assert set(df["model_condition"]) == set(conditions)
assert set(df["scope"]) == set(scopes)
assert set(df["projection"]) == set(projections)

required = [
    "model_condition",
    "scope",
    "projection",
    "word",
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
    "scope",
    "projection",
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
    for scope in scopes:
        for projection in projections:

            subset = df[
                (df["model_condition"] == condition) &
                (df["scope"] == scope) &
                (df["projection"] == projection)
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
print("Projection scopes:", len(scopes))
print("Projection types:", len(projections))
print("Matched case identities: PASSED")
print("Normalized effect verification: PASSED")

# Aggregate repeated prefixes within words

word_level = (
    df.groupby(
        [
            "model_condition",
            "scope",
            "projection",
            "word"
        ],
        as_index=False
    )
    .agg(
        prefix_cases=("original_eval_row_index", "size"),
        mean_normalized_ablation_effect=(
            "normalized_ablation_effect", "mean"
        )
    )
)

assert len(word_level) == 2800

word_level["component"] = np.where(
    word_level["projection"].isin([
        "gate_proj",
        "up_proj",
        "down_proj"
    ]),
    "mlp",
    "attention"
)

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

    bootstrap_means = x[
        bootstrap_indices
    ].mean(axis=1)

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

# F04: all 56 projection tests

results = []

for condition in conditions:
    for scope in scopes:
        for projection in projections:

            subset = word_level[
                (word_level["model_condition"] == condition) &
                (word_level["scope"] == scope) &
                (word_level["projection"] == projection)
            ].sort_values("word")

            assert len(subset) == 50

            result = paired_statistics(
                subset["mean_normalized_ablation_effect"]
            )

            component = (
                "mlp"
                if projection in [
                    "gate_proj",
                    "up_proj",
                    "down_proj"
                ]
                else "attention"
            )

            results.append({
                "family_id": "F04",
                "model_condition": condition,
                "scope": scope,
                "projection": projection,
                "component": component,
                "disabled_module_count": (
                    8 if scope == "all_adapted_layers"
                    else 1
                ),
                **result
            })

stats = pd.DataFrame(results)

assert len(stats) == 56

# Apply Holm correction across the entire F04 family

reject, adjusted, _, _ = multipletests(
    stats["p_value_raw"],
    alpha=ALPHA,
    method="holm"
)

stats["p_value_holm"] = adjusted
stats["significant_holm"] = reject

# Descriptive ranking within each condition and scope

stats["descriptive_rank"] = (
    stats.groupby(
        ["model_condition", "scope"]
    )["mean_effect"]
    .rank(
        ascending=False,
        method="min"
    )
    .astype(int)
)

ranking = stats.sort_values([
    "model_condition",
    "scope",
    "descriptive_rank"
])

# Descriptive component summary

component_summary = (
    stats.groupby(
        ["model_condition", "scope", "component"],
        as_index=False
    )
    .agg(
        projections=("projection", "size"),
        mean_projection_effect=("mean_effect", "mean"),
        median_projection_effect=("mean_effect", "median"),
        maximum_projection_effect=("mean_effect", "max"),
        minimum_projection_effect=("mean_effect", "min"),
        significant_projections=("significant_holm", "sum")
    )
)

assert len(component_summary) == 16

# Save results

outputs = {
    "lora_projection_word_effects.csv":
        word_level,
    "lora_projection_statistics.csv":
        stats,
    "lora_projection_statistical_ranking.csv":
        ranking,
    "lora_projection_component_summary.csv":
        component_summary
}

checksums = {}

for filename, table in outputs.items():

    path = RESULT_DIR / filename

    table.to_csv(path, index=False)

    checksums[str(path)] = sha256(path)

audit = {
    "step": 148,
    "protocol_sha256": protocol_hash,
    "source_sha256": source["sha256"],
    "source_records": len(df),
    "unique_words": 50,
    "matched_prefix_cases": 84,
    "projection_types": projections,
    "projection_scopes": scopes,
    "word_projection_condition_scope_records": len(word_level),
    "aggregation_unit": "word",
    "effect_unit": "log_probability_per_target_token",
    "bootstrap_resamples": B,
    "permutation_resamples": P,
    "random_seed": SEED,
    "confidence_level": 0.95,
    "families": {
        "F04": {
            "tests": 56,
            "significant": int(
                stats["significant_holm"].sum()
            ),
            "correction": "holm"
        }
    },
    "component_summary_type": "descriptive",
    "projection_ranking_type": "descriptive",
    "output_checksums": checksums,
    "new_training_performed": False,
    "status": "projection_statistics_complete"
}

audit_path = (
    RESULT_DIR /
    "lora_projection_statistics_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

# Display statistical results

columns = [
    "model_condition",
    "scope",
    "projection",
    "mean_effect",
    "ci95_low",
    "ci95_high",
    "paired_standardized_effect_dz",
    "p_value_holm",
    "significant_holm",
    "descriptive_rank"
]

for scope in scopes:

    print("\n" + "=" * 70)
    print("PROJECTION RESULTS:", scope.upper())
    print("=" * 70)

    print(
        ranking[
            ranking["scope"] == scope
        ][columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

print("\n" + "=" * 70)
print("DESCRIPTIVE COMPONENT SUMMARY")
print("=" * 70)

print(
    component_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n" + "=" * 70)
print("HIGHEST-RANKED PROJECTION PER CONDITION")
print("=" * 70)

print(
    ranking[
        ranking["descriptive_rank"] == 1
    ][[
        "model_condition",
        "scope",
        "projection",
        "mean_effect",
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
print("Source records: 4704/4704")
print("Word-level records: 2800/2800")
print("Projection types: 7")
print("Projection scopes: 2")
print("F04 tests completed: 56/56")
print("F04 significant tests:",
      audit["families"]["F04"]["significant"])
print("Holm correction: APPLIED")
print("Bootstrap resamples:", B)
print("Permutation resamples:", P)
print("New training performed: False")
print("STEP 148 COMPLETE")
