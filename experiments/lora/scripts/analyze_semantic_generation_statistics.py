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
print("STEP 151 — SEMANTIC ADOPTION STATISTICS")
print("=" * 70)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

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
    if f["family_id"] == "F07"
)

conditions = family["conditions"]
interventions = family["interventions"]
reference = family.get("reference", "full_adapter")

assert reference == "full_adapter"
assert family["expected_tests"] == 20
assert len(conditions) == 4
assert len(interventions) == 5

print("Frozen protocol checksum: PASSED")

# Verify semantic and lexical source datasets

source = protocol["source_audit"]["semantic_generation"]
lexical_source = protocol["source_audit"]["free_generation"]

source_path = Path(source["path"])
lexical_path = Path(lexical_source["path"])

assert sha256(source_path) == source["sha256"]
assert sha256(lexical_path) == lexical_source["sha256"]

df = pd.read_json(source_path, lines=True)
lexical = pd.read_json(lexical_path, lines=True)

assert len(df) == 4500
assert len(lexical) == 4500
assert df["word"].nunique() == 90

keys = [
    "model_condition",
    "intervention",
    "prompt_id"
]

required = keys + [
    "word",
    "meaning",
    "context",
    "prompt",
    "response",
    "adopted",
    "semantic_adopted",
    "semantic_label",
    "semantic_annotation_source"
]

assert set(required).issubset(df.columns)
assert not df.duplicated(keys).any()
assert not lexical.duplicated(keys).any()

identity_columns = keys + [
    "word",
    "meaning",
    "context",
    "prompt",
    "response",
    "adopted"
]

pd.testing.assert_frame_equal(
    df[identity_columns].sort_values(keys).reset_index(drop=True),
    lexical[identity_columns].sort_values(keys).reset_index(drop=True),
    check_dtype=False
)

assert df["adopted"].isin([True, False, 0, 1]).all()
assert df["semantic_adopted"].isin([True, False, 0, 1]).all()

df["adopted"] = df["adopted"].astype(int)
df["semantic_adopted"] = df["semantic_adopted"].astype(int)

df["label_normalized"] = (
    df["semantic_label"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.upper()
)

assert (
    df["semantic_adopted"] <= df["adopted"]
).all()

assert (
    df["semantic_adopted"] ==
    (
        (df["adopted"] == 1) &
        (df["label_normalized"] == "CORRECT")
    ).astype(int)
).all()

adopted = df[df["adopted"] == 1]

assert len(adopted) == 601

assert set(adopted["label_normalized"]) == {
    "CORRECT",
    "INCORRECT",
    "AMBIGUOUS"
}

assert adopted["label_normalized"].value_counts().to_dict() == {
    "CORRECT": 433,
    "INCORRECT": 97,
    "AMBIGUOUS": 71
}

assert adopted["semantic_annotation_source"].value_counts().to_dict() == {
    "existing_human_annotation": 148,
    "ai_assisted_preliminary": 453
}

df["ambiguous_adopted"] = (
    (df["adopted"] == 1) &
    (df["label_normalized"] == "AMBIGUOUS")
).astype(int)

df["incorrect_adopted"] = (
    (df["adopted"] == 1) &
    (df["label_normalized"] == "INCORRECT")
).astype(int)

df["semantic_including_ambiguous"] = (
    df["semantic_adopted"] +
    df["ambiguous_adopted"]
)

df["human_annotation"] = (
    df["semantic_annotation_source"] ==
    "existing_human_annotation"
).astype(int)

df["preliminary_annotation"] = (
    df["semantic_annotation_source"] ==
    "ai_assisted_preliminary"
).astype(int)

base = df[df["model_condition"] == "BASE"]

assert len(base) == 180
assert base["semantic_adopted"].sum() == 0

selected = df[
    df["model_condition"].isin(conditions)
].copy()

assert len(selected) == 4320

assert set(selected["intervention"]) == set(
    [reference] + interventions
)

identity = [
    "prompt_id",
    "word",
    "meaning",
    "context",
    "prompt"
]

base_identity = (
    base[identity]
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
        assert (subset.groupby("word").size() == 2).all()

        pd.testing.assert_frame_equal(
            subset[identity]
            .sort_values("prompt_id")
            .reset_index(drop=True),
            base_identity,
            check_dtype=False
        )

expected_semantic = {
    "full_adapter": 223,
    "layer_21_disabled": 58,
    "layer_24_disabled": 147,
    "global_up_disabled": 2,
    "global_gate_disabled": 3,
    "all_adapters_disabled": 0
}

for intervention, expected in expected_semantic.items():

    actual = selected.loc[
        selected["intervention"] == intervention,
        "semantic_adopted"
    ].sum()

    assert actual == expected

print("Semantic source checksum: PASSED")
print("Lexical source checksum: PASSED")
print("Source response identities: PASSED")
print("Paired prompt identities: PASSED")
print("Source records:", len(df))
print("Unique words:", df["word"].nunique())
print("Lexical adoptions:", len(adopted))
print("Correct semantic adoptions: 433")
print("Incorrect semantic adoptions: 97")
print("Ambiguous semantic adoptions: 71")
print("Existing human annotation responses: 148")
print("Preliminary annotation responses: 453")
print("Original semantic totals: REPRODUCED")

# Word-level aggregation

word_level = (
    selected.groupby(
        ["model_condition", "intervention", "word"],
        as_index=False
    )
    .agg(
        prompts=("prompt_id", "size"),
        lexical_adoptions=("adopted", "sum"),
        lexical_rate=("adopted", "mean"),
        semantic_adoptions=("semantic_adopted", "sum"),
        semantic_rate=("semantic_adopted", "mean"),
        ambiguous_adoptions=("ambiguous_adopted", "sum"),
        semantic_including_ambiguous_rate=(
            "semantic_including_ambiguous", "mean"
        ),
        human_annotations=("human_annotation", "sum"),
        preliminary_annotations=("preliminary_annotation", "sum")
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
        "effect_percentage_points": observed * 100,
        "median_effect": float(np.median(x)),
        "standard_deviation": sd,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "ci95_low_percentage_points": float(ci_low * 100),
        "ci95_high_percentage_points": float(ci_high * 100),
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

# F07 statistical comparisons

results = []
word_contrasts = []

for condition in conditions:

    subset = word_level[
        word_level["model_condition"] == condition
    ]

    pivot = subset.pivot(
        index="word",
        columns="intervention",
        values="semantic_rate"
    ).sort_index()

    inclusive = subset.pivot(
        index="word",
        columns="intervention",
        values="semantic_including_ambiguous_rate"
    ).sort_index()

    assert len(pivot) == 90
    assert not pivot.isna().any().any()
    assert not inclusive.isna().any().any()

    for intervention in interventions:

        difference = (
            pivot[reference] -
            pivot[intervention]
        )

        inclusive_difference = (
            inclusive[reference] -
            inclusive[intervention]
        )

        full_rate = float(pivot[reference].mean())
        intervention_rate = float(pivot[intervention].mean())

        results.append({
            "family_id": "F07",
            "model_condition": condition,
            "intervention": intervention,
            "reference": reference,
            "semantic_label_status": "mixed_human_preliminary",
            "full_adapter_semantic_rate": full_rate,
            "intervention_semantic_rate": intervention_rate,
            "full_adapter_semantic_pct": full_rate * 100,
            "intervention_semantic_pct": intervention_rate * 100,
            "relative_reduction_pct": (
                100 * (full_rate - intervention_rate) / full_rate
                if full_rate > 0 else None
            ),
            "inclusive_reduction_pp_descriptive": float(
                inclusive_difference.mean() * 100
            ),
            **paired_statistics(difference)
        })

        for word in pivot.index:

            word_contrasts.append({
                "model_condition": condition,
                "intervention": intervention,
                "word": word,
                "full_adapter_semantic_rate": float(
                    pivot.loc[word, reference]
                ),
                "intervention_semantic_rate": float(
                    pivot.loc[word, intervention]
                ),
                "paired_semantic_reduction": float(
                    difference.loc[word]
                ),
                "inclusive_semantic_reduction": float(
                    inclusive_difference.loc[word]
                )
            })

stats = pd.DataFrame(results)
contrast_df = pd.DataFrame(word_contrasts)

assert len(stats) == 20
assert len(contrast_df) == 1800

reject, adjusted, _, _ = multipletests(
    stats["p_value_raw"],
    alpha=ALPHA,
    method="holm"
)

stats["p_value_holm"] = adjusted
stats["significant_holm"] = reject

# Descriptive semantic precision

def summarize(frame, group_columns):

    result = (
        frame.groupby(group_columns, as_index=False)
        .agg(
            responses=("prompt_id", "size"),
            lexical_adoptions=("adopted", "sum"),
            correct_adoptions=("semantic_adopted", "sum"),
            incorrect_adoptions=("incorrect_adopted", "sum"),
            ambiguous_adoptions=("ambiguous_adopted", "sum"),
            human_annotations=("human_annotation", "sum"),
            preliminary_annotations=("preliminary_annotation", "sum")
        )
    )

    assert (
        result["correct_adoptions"] +
        result["incorrect_adoptions"] +
        result["ambiguous_adoptions"] ==
        result["lexical_adoptions"]
    ).all()

    result["lexical_adoption_pct"] = (
        100 * result["lexical_adoptions"] /
        result["responses"]
    )

    result["semantic_adoption_pct_preliminary"] = (
        100 * result["correct_adoptions"] /
        result["responses"]
    )

    result["semantic_adoption_including_ambiguous_pct"] = (
        100 *
        (
            result["correct_adoptions"] +
            result["ambiguous_adoptions"]
        ) /
        result["responses"]
    )

    denominator = result["lexical_adoptions"].replace(0, np.nan)

    result["semantic_precision_pct_preliminary"] = (
        100 * result["correct_adoptions"] / denominator
    )

    result["semantic_precision_including_ambiguous_pct"] = (
        100 *
        (
            result["correct_adoptions"] +
            result["ambiguous_adoptions"]
        ) /
        denominator
    )

    return result

condition_summary = summarize(
    selected,
    ["model_condition", "intervention"]
)

summary = summarize(
    selected,
    ["intervention"]
)

assert len(condition_summary) == 24
assert len(summary) == 6

significance_summary = (
    stats.groupby("intervention", as_index=False)
    .agg(
        significant_conditions=("significant_holm", "sum"),
        mean_reduction_pp=("effect_percentage_points", "mean")
    )
)

summary = summary.merge(
    significance_summary,
    on="intervention",
    how="left"
)

# Save outputs

outputs = {
    "lora_semantic_generation_word_rates.csv":
        word_level,
    "lora_semantic_generation_word_contrasts.csv":
        contrast_df,
    "lora_semantic_generation_statistics.csv":
        stats,
    "lora_semantic_generation_condition_summary.csv":
        condition_summary,
    "lora_semantic_generation_statistical_summary.csv":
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
    "step": 151,
    "protocol_sha256": protocol_hash,
    "source_sha256": source["sha256"],
    "lexical_source_sha256": lexical_source["sha256"],
    "source_records": len(df),
    "adapter_responses": len(selected),
    "base_responses": len(base),
    "unique_words": 90,
    "prompts_per_word": 2,
    "lexical_adoptions": 601,
    "correct_semantic_adoptions": 433,
    "incorrect_semantic_adoptions": 97,
    "ambiguous_semantic_adoptions": 71,
    "existing_human_annotation_responses": 148,
    "preliminary_annotation_responses": 453,
    "semantic_label_status": "mixed_human_preliminary",
    "word_level_rate_records": len(word_level),
    "word_level_contrast_records": len(contrast_df),
    "aggregation_unit": "word",
    "effect_unit": "semantic_adoption_rate",
    "bootstrap_resamples": B,
    "permutation_resamples": P,
    "random_seed": SEED,
    "confidence_level": 0.95,
    "families": {
        "F07": {
            "tests": 20,
            "significant": int(
                stats["significant_holm"].sum()
            ),
            "positive_significant": positive_significant,
            "negative_significant": negative_significant,
            "correction": "holm"
        }
    },
    "semantic_precision_analysis": "descriptive",
    "ambiguous_inclusive_analysis": "descriptive",
    "output_checksums": checksums,
    "new_training_performed": False,
    "status": "semantic_generation_statistics_complete"
}

audit_path = (
    RESULT_DIR /
    "lora_semantic_generation_statistics_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

print("\n" + "=" * 70)
print("F07 — SEMANTIC ADOPTION STATISTICAL RESULTS")
print("=" * 70)

columns = [
    "model_condition",
    "intervention",
    "full_adapter_semantic_pct",
    "intervention_semantic_pct",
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
print("SEMANTIC ADOPTION AND PRECISION SUMMARY")
print("=" * 70)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n" + "=" * 70)
print("AMBIGUOUS-INCLUSIVE SENSITIVITY")
print("=" * 70)

print(
    stats[[
        "model_condition",
        "intervention",
        "effect_percentage_points",
        "inclusive_reduction_pp_descriptive"
    ]].to_string(index=False)
)

print("\nOUTPUT FILES")

for path in checksums:
    print(path)

print(audit_path)

print("\nFINAL VALIDATION")
print("=" * 70)
print("Protocol checksum: PASSED")
print("Semantic source checksum: PASSED")
print("Lexical source checksum: PASSED")
print("Source records: 4500/4500")
print("Paired prompt identities: PASSED")
print("Original semantic totals: REPRODUCED")
print("Unique words: 90/90")
print("Word-level rate records: 2160/2160")
print("Word-level contrast records: 1800/1800")
print("F07 tests completed: 20/20")
print("F07 significant tests:",
      audit["families"]["F07"]["significant"])
print("Significant semantic adoption reductions:",
      positive_significant)
print("Significant semantic adoption increases:",
      negative_significant)
print("Semantic precision summary: COMPLETE")
print("Ambiguous-inclusive sensitivity: COMPLETE")
print("Holm correction: APPLIED")
print("Bootstrap resamples:", B)
print("Permutation resamples:", P)
print("New training performed: False")
print("STEP 151 COMPLETE")
