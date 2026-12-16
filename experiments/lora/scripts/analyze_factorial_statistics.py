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
print("STEP 146 — FACTORIAL STATISTICAL ANALYSIS")
print("=" * 70)

# --------------------------------------------------
# 1. Verify frozen statistical protocol
# --------------------------------------------------

protocol_path = (
    PROTOCOL_DIR /
    "lora_phase5_statistical_protocol.json"
)

checksum_path = (
    PROTOCOL_DIR /
    "lora_phase5_statistical_protocol.sha256"
)

expected_protocol_hash = (
    checksum_path.read_text().split()[0]
)

protocol_hash = hashlib.sha256(
    protocol_path.read_bytes()
).hexdigest()

assert protocol_hash == expected_protocol_hash

protocol = json.loads(protocol_path.read_text())

methods = protocol["statistical_methods"]

family = next(
    f for f in protocol["comparison_families"]
    if f["family_id"] == "F01"
)

assert family["expected_tests"] == 3
assert family["correction"] == "holm"

B = methods["bootstrap_resamples"]
P = methods["permutation_resamples"]
SEED = methods["random_seed"]
ALPHA = methods["alpha"]

print("Frozen protocol checksum: PASSED")

# --------------------------------------------------
# 2. Verify source dataset
# --------------------------------------------------

source_info = protocol["source_audit"]["free_generation"]
source_path = Path(source_info["path"])

source_hash = hashlib.sha256(
    source_path.read_bytes()
).hexdigest()

assert source_hash == source_info["sha256"]

df = pd.read_json(source_path, lines=True)

assert len(df) == 4500

print("Source checksum: PASSED")

# --------------------------------------------------
# 3. Select original full-adapter observations
# --------------------------------------------------

conditions = protocol["conditions"]

full = df[
    (df["intervention"] == "full_adapter") &
    (df["model_condition"].isin(conditions))
].copy()

assert len(full) == 720
assert full["word"].nunique() == 90
assert full["adopted"].notna().all()
assert full["adopted"].isin([True, False, 0, 1]).all()

assert not full.duplicated(
    ["model_condition", "prompt_id"]
).any()

assert full.groupby(
    ["model_condition", "word"]
).size().eq(2).all()

prompt_sets = [
    set(
        zip(
            full.loc[
                full["model_condition"] == c,
                "word"
            ],
            full.loc[
                full["model_condition"] == c,
                "prompt_id"
            ]
        )
    )
    for c in conditions
]

assert all(
    s == prompt_sets[0]
    for s in prompt_sets
)

assert len(prompt_sets[0]) == 180

full["adopted"] = full["adopted"].astype(float)

print("Full-adapter observations:", len(full))
print("Unique words:", full["word"].nunique())
print("Paired prompt identities: PASSED")

# --------------------------------------------------
# 4. Reproduce original condition-level results
# --------------------------------------------------

condition_summary = (
    full.groupby("model_condition")
    .agg(
        responses=("adopted", "size"),
        adoptions=("adopted", "sum"),
        adoption_rate=("adopted", "mean"),
        unique_words=("word", "nunique")
    )
    .reindex(conditions)
    .reset_index()
)

expected_adoptions = [44, 66, 74, 129]

assert (
    condition_summary["adoptions"].tolist()
    == expected_adoptions
)

condition_summary["adoption_pct"] = (
    100 * condition_summary["adoption_rate"]
)

print("\nCONDITION-LEVEL ADOPTION")
print(condition_summary.to_string(index=False))

# --------------------------------------------------
# 5. Aggregate by word
# --------------------------------------------------

word_rates = (
    full.groupby(
        ["word", "model_condition"]
    )["adopted"]
    .mean()
    .unstack("model_condition")
    .reindex(columns=conditions)
    .sort_index()
)

assert word_rates.shape == (90, 4)
assert word_rates.notna().all().all()

ll = word_rates["low_freq_low_div"]
lh = word_rates["low_freq_high_div"]
hl = word_rates["high_freq_low_div"]
hh = word_rates["high_freq_high_div"]

# --------------------------------------------------
# 6. Construct paired factorial contrasts
# --------------------------------------------------

contrasts = {
    "frequency_main_effect":
        ((hl + hh) - (ll + lh)) / 2,

    "diversity_main_effect":
        ((lh + hh) - (ll + hl)) / 2,

    "frequency_diversity_interaction":
        (hh - hl) - (lh - ll)
}

word_contrasts = word_rates.copy()

for name, values in contrasts.items():
    word_contrasts[name] = values

# --------------------------------------------------
# 7. Word-level statistical tests
# --------------------------------------------------

rng = np.random.default_rng(SEED)

n = len(word_rates)

bootstrap_indices = rng.integers(
    0, n, size=(B, n)
)

signs = rng.choice(
    [-1.0, 1.0],
    size=(P, n)
)

results = []

for name, values in contrasts.items():

    x = values.to_numpy(dtype=float)

    assert len(x) == 90
    assert np.isfinite(x).all()

    observed = float(x.mean())

    bootstrap_means = (
        x[bootstrap_indices].mean(axis=1)
    )

    ci_low, ci_high = np.quantile(
        bootstrap_means,
        [ALPHA / 2, 1 - ALPHA / 2]
    )

    permutation_means = (
        signs * x[None, :]
    ).mean(axis=1)

    extreme = int(
        np.sum(
            np.abs(permutation_means)
            >= abs(observed) - 1e-12
        )
    )

    p_value = (extreme + 1) / (P + 1)

    sd = float(x.std(ddof=1))

    paired_dz = (
        observed / sd if sd > 0 else None
    )

    results.append({
        "family_id": "F01",
        "contrast": name,
        "unique_words": n,
        "mean_difference": observed,
        "effect_percentage_points": 100 * observed,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "ci95_low_percentage_points":
            100 * float(ci_low),
        "ci95_high_percentage_points":
            100 * float(ci_high),
        "paired_standardized_effect_dz": paired_dz,
        "positive_words": int((x > 0).sum()),
        "negative_words": int((x < 0).sum()),
        "zero_difference_words": int((x == 0).sum()),
        "p_value_raw": float(p_value),
        "bootstrap_resamples": B,
        "permutation_resamples": P,
        "random_seed": SEED,
        "status": "valid"
    })

results_df = pd.DataFrame(results)

assert len(results_df) == family["expected_tests"]

# --------------------------------------------------
# 8. Holm multiple-comparison correction
# --------------------------------------------------

reject, corrected, _, _ = multipletests(
    results_df["p_value_raw"],
    alpha=ALPHA,
    method="holm"
)

results_df["p_value_holm"] = corrected
results_df["significant_holm"] = reject

assert results_df["p_value_holm"].between(0, 1).all()

assert (
    results_df["p_value_holm"]
    >= results_df["p_value_raw"] - 1e-12
).all()

# --------------------------------------------------
# 9. Save reproducible results
# --------------------------------------------------

summary_path = (
    RESULT_DIR /
    "lora_factorial_condition_summary.csv"
)

words_path = (
    RESULT_DIR /
    "lora_factorial_word_contrasts.csv"
)

statistics_path = (
    RESULT_DIR /
    "lora_factorial_statistics.csv"
)

audit_path = (
    RESULT_DIR /
    "lora_factorial_statistics_audit.json"
)

condition_summary.to_csv(
    summary_path, index=False
)

word_contrasts.reset_index().to_csv(
    words_path, index=False
)

results_df.to_csv(
    statistics_path, index=False
)

outputs = [
    summary_path,
    words_path,
    statistics_path
]

audit = {
    "step": 146,
    "family_id": "F01",
    "protocol_sha256": protocol_hash,
    "source_sha256": source_hash,
    "source_records": len(df),
    "analyzed_responses": len(full),
    "unique_words": n,
    "conditions": conditions,
    "prompts_per_word_per_condition": 2,
    "aggregation_unit": "word",
    "planned_tests": 3,
    "completed_tests": len(results_df),
    "valid_tests": len(results_df),
    "bootstrap_resamples": B,
    "permutation_resamples": P,
    "random_seed": SEED,
    "correction": "holm",
    "significant_tests": int(reject.sum()),
    "output_checksums": {
        str(path): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in outputs
    },
    "new_training_performed": False,
    "status": "factorial_statistics_complete"
}

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

# --------------------------------------------------
# 10. Display final results
# --------------------------------------------------

print("\n" + "=" * 70)
print("FACTORIAL STATISTICAL RESULTS")
print("=" * 70)

display_columns = [
    "contrast",
    "effect_percentage_points",
    "ci95_low_percentage_points",
    "ci95_high_percentage_points",
    "paired_standardized_effect_dz",
    "p_value_raw",
    "p_value_holm",
    "significant_holm"
]

print(
    results_df[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nWORD-LEVEL EFFECT DISTRIBUTION")

print(
    results_df[
        [
            "contrast",
            "positive_words",
            "negative_words",
            "zero_difference_words"
        ]
    ].to_string(index=False)
)

print("\nOUTPUT FILES")

for path in outputs + [audit_path]:
    print(path)

print("\nFINAL VALIDATION")
print("=" * 70)
print("Protocol checksum: PASSED")
print("Source checksum: PASSED")
print("Original adoption totals: REPRODUCED")
print("Full-adapter responses:", len(full))
print("Paired words:", n)
print("Factorial tests completed: 3/3")
print("Bootstrap resamples:", B)
print("Permutation resamples:", P)
print("Holm correction: APPLIED")
print("Significant tests:", int(reject.sum()))
print("New training performed: False")
print("STEP 146 COMPLETE")
