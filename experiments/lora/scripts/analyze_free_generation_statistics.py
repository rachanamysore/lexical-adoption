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
print("STEP 150 — FREE-GENERATION INTERVENTION STATISTICS")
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
    if f["family_id"] == "F06"
)

conditions = family["conditions"]
interventions = family["interventions"]
reference = family["reference"]

assert family["expected_tests"] == 20
assert reference == "full_adapter"

print("Frozen protocol checksum: PASSED")

# Verify source dataset

source = protocol["source_audit"]["free_generation"]
source_path = Path(source["path"])

assert sha256(source_path) == source["sha256"]

df = pd.read_json(source_path, lines=True)

assert len(df) == 4500
assert df["word"].nunique() == 90

required = [
    "model_condition",
    "intervention",
    "prompt_id",
    "word",
    "meaning",
    "context",
    "prompt",
    "adopted"
]

assert set(required).issubset(df.columns)
assert not df[required].isna().any().any()

assert df["adopted"].isin([True, False, 0, 1]).all()

df["adopted"] = df["adopted"].astype(int)

assert not df.duplicated([
    "model_condition",
    "intervention",
    "prompt_id"
]).any()

base = df[df["model_condition"] == "BASE"].copy()

assert len(base) == 180
assert base["adopted"].sum() == 0
assert base["word"].nunique() == 90

selected = df[
    df["model_condition"].isin(conditions)
].copy()

assert len(selected) == 4320

assert set(selected["intervention"]) == set(
    [reference] + interventions
)

identity_columns = [
    "prompt_id",
    "word",
    "meaning",
    "context",
    "prompt"
]

reference_identities = (
    base[identity_columns]
    .sort_values("prompt_id")
    .reset_index(drop=True)
)

for condition in conditions:
    for intervention in [reference] + interventions:

        subset = selected[
            (selected["model_condition"] == condition) &
            (selected["intervention"] == intervention)
        ]

        assert len(subset) == 180
        assert subset["word"].nunique() == 90

        assert (
            subset.groupby("word").size() == 2
        ).all()

        identities = (
            subset[identity_columns]
            .sort_values("prompt_id")
            .reset_index(drop=True)
        )

        pd.testing.assert_frame_equal(
            identities,
            reference_identities,
            check_dtype=False
        )

print("Source checksum: PASSED")
print("Source records:", len(df))
print("BASE responses:", len(base))
print("Adapter responses:", len(selected))
print("Unique words: 90")
print("Prompts per word: 2")
print("Paired prompt identities: PASSED")

# Verify original adoption totals

expected_full = {
    "low_freq_low_div": 44,
    "low_freq_high_div": 66,
    "high_freq_low_div": 74,
    "high_freq_high_div": 129
}

expected_interventions = {
    "layer_21_disabled": 81,
    "layer_24_disabled": 199,
    "global_up_disabled": 5,
    "global_gate_disabled": 3,
    "all_adapters_disabled": 0
}

full = selected[
    selected["intervention"] == reference
]

for condition, expected in expected_full.items():

    actual = full.loc[
        full["model_condition"] == condition,
        "adopted"
    ].sum()

    assert actual == expected

for intervention, expected in expected_interventions.items():

    actual = selected.loc[
        selected["intervention"] == intervention,
        "adopted"
    ].sum()

    assert actual == expected

print("Original adoption totals: REPRODUCED")

# Aggregate generation outcomes by word

word_level = (
    selected.groupby(
        ["model_condition", "intervention", "word"],
        as_index=False
    )
    .agg(
        prompts=("prompt_id", "size"),
        lexical_adoptions=("adopted", "sum"),
        lexical_adoption_rate=("adopted", "mean")
    )
)

assert len(word_level) == 2160
assert (word_level["prompts"] == 2).all()

rng = np.random.default_rng(SEED)

def paired_statistics(values):

    x = np.asarray(values, dtype=np.float64)

    assert len(x) == 90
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
        "effect_percentage_points": observed * 100,
        "median_effect": float(np.median(x)),
        "standard_deviation": sd,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "ci95_low_percentage_points": float(ci_low * 100),
        "ci95_high_percentage_points": float(ci_high * 100),
        "paired_standardized_effect_dz": dz,
        "positive_words": int((x > 0).sum()),
        "negative_words": int((x < 0).sum()),
        "zero_difference_words": int((x == 0).sum()),
        "p_value_raw": p_value,
        "bootstrap_resamples": B,
        "permutation_resamples": P
    }

# F06: paired intervention effects

results = []
word_contrasts = []

for condition in conditions:

    subset = word_level[
        word_level["model_condition"] == condition
    ]

    pivot = subset.pivot(
        index="word",
        columns="intervention",
        values="lexical_adoption_rate"
    ).sort_index()

    assert len(pivot) == 90
    assert not pivot.isna().any().any()

    condition_rows = selected[
        selected["model_condition"] == condition
    ]

    prompt_pivot = condition_rows.pivot(
        index="prompt_id",
        columns="intervention",
        values="adopted"
    ).sort_index()

    assert len(prompt_pivot) == 180
    assert not prompt_pivot.isna().any().any()

    for intervention in interventions:

        difference = (
            pivot[reference] -
            pivot[intervention]
        )

        result = paired_statistics(difference)

        full_rate = float(pivot[reference].mean())

        intervention_rate = float(
            pivot[intervention].mean()
        )

        lost = int(
            (
                (prompt_pivot[reference] == 1) &
                (prompt_pivot[intervention] == 0)
            ).sum()
        )

        gained = int(
            (
                (prompt_pivot[reference] == 0) &
                (prompt_pivot[intervention] == 1)
            ).sum()
        )

        retained = int(
            (
                (prompt_pivot[reference] == 1) &
                (prompt_pivot[intervention] == 1)
            ).sum()
        )

        neither = int(
            (
                (prompt_pivot[reference] == 0) &
                (prompt_pivot[intervention] == 0)
            ).sum()
        )

        assert lost + gained + retained + neither == 180

        assert np.isclose(
            difference.mean(),
            (lost - gained) / 180
        )

        results.append({
            "family_id": "F06",
            "model_condition": condition,
            "intervention": intervention,
            "reference": reference,
            "full_adapter_adoptions": int(
                prompt_pivot[reference].sum()
            ),
            "intervention_adoptions": int(
                prompt_pivot[intervention].sum()
            ),
            "full_adapter_rate": full_rate,
            "intervention_rate": intervention_rate,
            "full_adapter_pct": full_rate * 100,
            "intervention_pct": intervention_rate * 100,
            "relative_reduction_pct": (
                100 * (full_rate - intervention_rate)
                / full_rate
                if full_rate > 0 else None
            ),
            "lost_adoptions": lost,
            "gained_adoptions": gained,
            "retained_adoptions": retained,
            "neither_adopted": neither,
            **result
        })

        for word in pivot.index:

            word_contrasts.append({
                "model_condition": condition,
                "intervention": intervention,
                "word": word,
                "full_adapter_rate": float(
                    pivot.loc[word, reference]
                ),
                "intervention_rate": float(
                    pivot.loc[word, intervention]
                ),
                "paired_reduction": float(
                    difference.loc[word]
                )
            })

stats = pd.DataFrame(results)
contrast_df = pd.DataFrame(word_contrasts)

assert len(stats) == 20
assert len(contrast_df) == 1800

# Holm correction across F06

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
        "significant_adoption_reduction",
        "significant_adoption_increase"
    ],
    default="not_statistically_significant"
)

# Descriptive intervention summary

summary = (
    stats.groupby(
        "intervention",
        as_index=False
    )
    .agg(
        conditions=("model_condition", "size"),
        full_adapter_adoptions=(
            "full_adapter_adoptions", "sum"
        ),
        intervention_adoptions=(
            "intervention_adoptions", "sum"
        ),
        mean_reduction_pp=(
            "effect_percentage_points", "mean"
        ),
        lost_adoptions=("lost_adoptions", "sum"),
        gained_adoptions=("gained_adoptions", "sum"),
        significant_conditions=("significant_holm", "sum")
    )
)

assert len(summary) == 5

summary["relative_reduction_pct"] = (
    100 *
    (
        summary["full_adapter_adoptions"] -
        summary["intervention_adoptions"]
    ) /
    summary["full_adapter_adoptions"]
)

# Save outputs

outputs = {
    "lora_free_generation_word_rates.csv":
        word_level,
    "lora_free_generation_word_contrasts.csv":
        contrast_df,
    "lora_free_generation_statistics.csv":
        stats,
    "lora_free_generation_statistical_summary.csv":
        summary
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
    "step": 150,
    "protocol_sha256": protocol_hash,
    "source_sha256": source["sha256"],
    "source_records": len(df),
    "base_responses": len(base),
    "adapter_responses": len(selected),
    "unique_words": 90,
    "prompts_per_word": 2,
    "word_level_rate_records": len(word_level),
    "word_level_contrast_records": len(contrast_df),
    "aggregation_unit": "word",
    "effect_unit": "lexical_adoption_rate",
    "bootstrap_resamples": B,
    "permutation_resamples": P,
    "random_seed": SEED,
    "confidence_level": 0.95,
    "families": {
        "F06": {
            "tests": 20,
            "significant": int(
                stats["significant_holm"].sum()
            ),
            "positive_significant": positive_significant,
            "negative_significant": negative_significant,
            "correction": "holm"
        }
    },
    "original_adoption_totals_reproduced": True,
    "paired_prompt_identities_verified": True,
    "output_checksums": checksums,
    "new_training_performed": False,
    "status": "free_generation_statistics_complete"
}

audit_path = (
    RESULT_DIR /
    "lora_free_generation_statistics_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

# Display results

print("\n" + "=" * 70)
print("F06 — FREE-GENERATION STATISTICAL RESULTS")
print("=" * 70)

columns = [
    "model_condition",
    "intervention",
    "full_adapter_pct",
    "intervention_pct",
    "effect_percentage_points",
    "ci95_low_percentage_points",
    "ci95_high_percentage_points",
    "p_value_raw",
    "p_value_holm",
    "significant_holm"
]

print(
    stats[columns].to_string(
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

print("\nOUTPUT FILES")

for path in checksums:
    print(path)

print(audit_path)

print("\nFINAL VALIDATION")
print("=" * 70)
print("Protocol checksum: PASSED")
print("Source checksum: PASSED")
print("Source records: 4500/4500")
print("Adapter responses: 4320/4320")
print("BASE responses: 180/180")
print("Paired prompt identities: PASSED")
print("Original adoption totals: REPRODUCED")
print("Unique words: 90/90")
print("Word-level rate records: 2160/2160")
print("Word-level contrast records: 1800/1800")
print("F06 tests completed: 20/20")
print("F06 significant tests:",
      audit["families"]["F06"]["significant"])
print("Significant adoption reductions:",
      positive_significant)
print("Significant adoption increases:",
      negative_significant)
print("Holm correction: APPLIED")
print("Bootstrap resamples:", B)
print("Permutation resamples:", P)
print("New training performed: False")
print("STEP 150 COMPLETE")
