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
print("STEP 149 — LEXICAL SPECIFICITY STATISTICS")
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
    if f["family_id"] == "F05"
)

conditions = family["conditions"]
interventions = family["interventions"]
outcomes = family["outcomes"]

assert family["expected_tests"] == 40

print("Frozen protocol checksum: PASSED")

# Verify source

source = protocol["source_audit"]["specificity"]
source_path = Path(source["path"])

assert sha256(source_path) == source["sha256"]

df = pd.read_csv(source_path)

assert len(df) == 960
assert df["word"].nunique() == 40

required = [
    "model_condition",
    "intervention",
    "word",
    "correct_effect",
    "unrelated_effect",
    "english_effect",
    "lexical_specificity",
    "invented_vs_english_specificity",
    "token_length_matched"
]

assert set(required).issubset(df.columns)
assert not df[required].isna().any().any()

assert not df.duplicated([
    "model_condition",
    "intervention",
    "word"
]).any()

assert set(df["model_condition"]) == set(conditions)

assert np.allclose(
    df["correct_effect"] - df["unrelated_effect"],
    df["lexical_specificity"],
    atol=1e-7,
    rtol=1e-7
)

assert np.allclose(
    df["correct_effect"] - df["english_effect"],
    df["invented_vs_english_specificity"],
    atol=1e-7,
    rtol=1e-7
)

# Verify discovery and specificity populations

integrated_source = protocol["source_audit"]["integrated_dataset"]
integrated_path = Path(integrated_source["path"])

assert sha256(integrated_path) == integrated_source["sha256"]

integrated = pd.read_csv(integrated_path)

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
assert set(df["word"]) == specificity_words

selected = df[
    df["intervention"].isin(interventions)
].copy()

assert len(selected) == 800

for condition in conditions:
    for intervention in interventions:

        subset = selected[
            (selected["model_condition"] == condition) &
            (selected["intervention"] == intervention)
        ]

        assert len(subset) == 40
        assert set(subset["word"]) == specificity_words

print("Source checksum: PASSED")
print("Integrated dataset checksum: PASSED")
print("Source records:", len(df))
print("Selected intervention records:", len(selected))
print("Discovery words:", len(discovery_words))
print("Specificity-control words:", len(specificity_words))
print("Discovery-specificity overlap: 0")
print("Contrast reconstruction: PASSED")
print("Matched word identities: PASSED")

rng = np.random.default_rng(SEED)

def paired_statistics(values):

    x = np.asarray(values, dtype=np.float64)

    assert len(x) == 40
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

# F05: lexical specificity tests

results = []
word_records = []

for condition in conditions:
    for intervention in interventions:

        subset = selected[
            (selected["model_condition"] == condition) &
            (selected["intervention"] == intervention)
        ].sort_values("word")

        assert len(subset) == 40

        for outcome in outcomes:

            result = paired_statistics(subset[outcome])

            results.append({
                "family_id": "F05",
                "model_condition": condition,
                "intervention": intervention,
                "outcome": outcome,
                "mean_correct_effect": float(
                    subset["correct_effect"].mean()
                ),
                "mean_unrelated_effect": float(
                    subset["unrelated_effect"].mean()
                ),
                "mean_english_effect": float(
                    subset["english_effect"].mean()
                ),
                **result
            })

            for row in subset.itertuples(index=False):

                word_records.append({
                    "model_condition": condition,
                    "intervention": intervention,
                    "outcome": outcome,
                    "word": row.word,
                    "correct_effect": row.correct_effect,
                    "unrelated_effect": row.unrelated_effect,
                    "english_effect": row.english_effect,
                    "specificity_effect": getattr(row, outcome),
                    "token_length_matched": row.token_length_matched
                })

stats = pd.DataFrame(results)
word_level = pd.DataFrame(word_records)

assert len(stats) == 40
assert len(word_level) == 1600

# Holm correction

reject, adjusted, _, _ = multipletests(
    stats["p_value_raw"],
    alpha=ALPHA,
    method="holm"
)

stats["p_value_holm"] = adjusted
stats["significant_holm"] = reject

stats["effect_direction"] = np.select(
    [
        stats["mean_effect"] > 0,
        stats["mean_effect"] < 0
    ],
    [
        "correct_target_greater",
        "control_target_greater"
    ],
    default="zero"
)

stats["interpretation"] = np.select(
    [
        stats["significant_holm"] &
        (stats["mean_effect"] > 0),

        stats["significant_holm"] &
        (stats["mean_effect"] < 0)
    ],
    [
        "significant_positive_specificity",
        "significant_negative_specificity"
    ],
    default="not_statistically_significant"
)

# Token-length-matched descriptive analysis

matched = selected[
    selected["token_length_matched"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "1.0"])
].copy()

matched_summary = (
    matched.groupby(
        ["model_condition", "intervention"],
        as_index=False
    )
    .agg(
        matched_words=("word", "nunique"),
        mean_lexical_specificity=(
            "lexical_specificity", "mean"
        )
    )
)

matched_summary["analysis_type"] = (
    "descriptive_invented_token_length_matched"
)

summary = (
    stats.groupby(
        ["outcome", "intervention"],
        as_index=False
    )
    .agg(
        conditions=("model_condition", "size"),
        mean_effect_across_conditions=("mean_effect", "mean"),
        significant_conditions=("significant_holm", "sum")
    )
)

assert len(summary) == 10

# Save outputs

outputs = {
    "lora_specificity_word_effects.csv": word_level,
    "lora_specificity_statistics.csv": stats,
    "lora_specificity_statistical_summary.csv": summary,
    "lora_specificity_token_matched_summary.csv": matched_summary
}

checksums = {}

for filename, table in outputs.items():

    path = RESULT_DIR / filename
    table.to_csv(path, index=False)
    checksums[str(path)] = sha256(path)

positive_significant = int(
    (
        stats["significant_holm"] &
        (stats["mean_effect"] > 0)
    ).sum()
)

negative_significant = int(
    (
        stats["significant_holm"] &
        (stats["mean_effect"] < 0)
    ).sum()
)

audit = {
    "step": 149,
    "protocol_sha256": protocol_hash,
    "source_sha256": source["sha256"],
    "integrated_source_sha256": integrated_source["sha256"],
    "source_records": len(df),
    "selected_records": len(selected),
    "unique_words": 40,
    "discovery_words": 50,
    "discovery_specificity_overlap": 0,
    "word_level_contrast_records": len(word_level),
    "aggregation_unit": "word",
    "effect_unit": "log_probability_per_target_token",
    "bootstrap_resamples": B,
    "permutation_resamples": P,
    "random_seed": SEED,
    "confidence_level": 0.95,
    "families": {
        "F05": {
            "tests": 40,
            "significant": int(stats["significant_holm"].sum()),
            "positive_significant": positive_significant,
            "negative_significant": negative_significant,
            "correction": "holm"
        }
    },
    "token_matched_analysis": {
        "type": "descriptive",
        "matched_unique_words": int(matched["word"].nunique()),
        "matched_records": len(matched),
        "new_statistical_tests": 0
    },
    "output_checksums": checksums,
    "new_training_performed": False,
    "status": "specificity_statistics_complete"
}

audit_path = RESULT_DIR / "lora_specificity_statistics_audit.json"

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

# Display results

columns = [
    "model_condition",
    "intervention",
    "mean_effect",
    "ci95_low",
    "ci95_high",
    "paired_standardized_effect_dz",
    "p_value_raw",
    "p_value_holm",
    "significant_holm",
    "interpretation"
]

for outcome in outcomes:

    print("\n" + "=" * 70)
    print(outcome.upper())
    print("=" * 70)

    print(
        stats.loc[
            stats["outcome"] == outcome,
            columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

print("\n" + "=" * 70)
print("INTERVENTION SUMMARY")
print("=" * 70)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n" + "=" * 70)
print("TOKEN-LENGTH-MATCHED DESCRIPTIVE RESULTS")
print("=" * 70)

print(
    matched_summary.to_string(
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
print("Integrated source checksum: PASSED")
print("Source records: 960/960")
print("Selected records: 800/800")
print("Specificity-control words: 40/40")
print("Discovery-specificity overlap: 0")
print("Word-level contrast records: 1600/1600")
print("F05 tests completed: 40/40")
print("F05 significant tests:",
      audit["families"]["F05"]["significant"])
print("Positive significant effects:", positive_significant)
print("Negative significant effects:", negative_significant)
print("Token-length-matched words:", matched["word"].nunique())
print("Holm correction: APPLIED")
print("Bootstrap resamples:", B)
print("Permutation resamples:", P)
print("New training performed: False")
print("STEP 149 COMPLETE")
