from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import csv
import time
import numpy as np

START = time.time()

ROOT = Path.home() / "lexical-adoption-comparison"
RESULTS = ROOT / "results"
PROTOCOLS = ROOT / "protocols"

SOURCE = RESULTS / "matched_semantic_scores.jsonl"

AUDIT_PATH = (
    PROTOCOLS / "matched_semantic_merge_audit.json"
)

SEED = 42
N_BOOTSTRAP = 10000
N_PERMUTATION = 10000

CONDITIONS = [
    "low_freq_low_div",
    "low_freq_high_div",
    "high_freq_low_div",
    "high_freq_high_div"
]

METHODS = ["ICL", "LoRA"]

CONTEXTS = [
    "shipping",
    "community events"
]

SCOPES = {
    "shipping": ["shipping"],
    "community_events": ["community events"],
    "pooled": CONTEXTS
}

OUTCOMES = {
    "strict_semantic": "semantic_adopted",
    "inclusive_semantic": "semantic_adopted_inclusive"
}

rng = np.random.default_rng(SEED)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

def write_csv(path, rows):
    assert rows, path
    fields = list(dict.fromkeys(
        key for row in rows for key in row
    ))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )

def percentage(n, d):
    return 100 * n / d if d else None

def outcome_key(row):
    return (
        row["method"],
        row["model_condition"],
        row["word"],
        row["context"]
    )

print("=" * 80)
print("STEP 171 — COMPLETE MATCHED SEMANTIC STATISTICS")
print("=" * 80)

# ==========================================================
# 1. INPUT VALIDATION
# ==========================================================

audit = json.loads(AUDIT_PATH.read_text())

assert audit["status"] == (
    "matched_semantic_annotation_merge_complete"
)

for relative, expected in audit["output_checksums"].items():
    path = ROOT / relative
    assert sha256(path) == expected, relative
    print(relative, "| PASSED")

rows = read_jsonl(SOURCE)

assert len(rows) == 1620
assert sum(r["adopted"] for r in rows) == 803
assert sum(r["semantic_adopted"] for r in rows) == 581
assert sum(r["semantic_adopted_inclusive"] for r in rows) == 715

assert Counter(
    r["semantic_annotation_type"] for r in rows
) == {
    "human_recorded": 63,
    "preliminary_ai": 740,
    "not_applicable": 817
}

assert Counter(
    r["semantic_label"]
    for r in rows if r["adopted"]
) == {
    "CORRECT": 581,
    "INCORRECT": 88,
    "AMBIGUOUS": 134
}

assert all(
    r["semantic_adopted"] ==
    (r["semantic_label"] == "CORRECT")
    for r in rows
)

assert all(
    r["semantic_adopted_inclusive"] ==
    (r["semantic_label"] in {"CORRECT", "AMBIGUOUS"})
    for r in rows
)

words = sorted({r["word"] for r in rows})

assert len(words) == 90

lookup = {outcome_key(r): r for r in rows}

assert len(lookup) == 1620

for word in words:
    for context in CONTEXTS:
        assert ("BASE", "BASE", word, context) in lookup

        for method in METHODS:
            for condition in CONDITIONS:
                assert (
                    method, condition, word, context
                ) in lookup

assert Counter(r["method"] for r in rows) == {
    "BASE": 180,
    "ICL": 720,
    "LoRA": 720
}

print("\nInput validation: PASSED")
print("Responses:", len(rows))
print("Unique words:", len(words))
print("Strict semantic adoptions: 581")
print("Inclusive semantic adoptions: 715")

# ==========================================================
# 2. FREEZE STATISTICAL PROTOCOL
# ==========================================================

protocol = {
    "step": 171,
    "source_sha256": sha256(SOURCE),
    "merge_audit_sha256": sha256(AUDIT_PATH),
    "analysis_unit": "invented_word",
    "words": 90,
    "primary_context": "shipping",
    "secondary_context": "community events",
    "pooled_contexts": CONTEXTS,
    "primary_semantic_outcome": "CORRECT",
    "sensitivity_semantic_outcome": "CORRECT_or_AMBIGUOUS",
    "bootstrap_iterations": N_BOOTSTRAP,
    "permutation_iterations": N_PERMUTATION,
    "seed": SEED,
    "confidence_interval": "95_percent_word_bootstrap_percentile",
    "hypothesis_test": "two_sided_paired_word_sign_flip",
    "permutation_p_value": "plus_one_correction",
    "multiple_comparison_correction": "Holm",
    "correction_families": (
        "separate_by_outcome_scope_and_contrast_family"
    ),
    "direct_method_tests_per_family": 5,
    "factorial_tests_per_family": 9,
    "conditional_precision_analysis": (
        "descriptive_ratio_with_paired_word_bootstrap"
    ),
    "annotation_provenance_analysis": "descriptive",
    "semantic_annotation_status": "mixed_human_preliminary",
    "protocol_timing": (
        "defined_after_descriptive_results_before_inferential_analysis"
    ),
    "factorial_definitions": {
        "frequency": "(HL + HH - LL - LH) / 2",
        "diversity": "(LH + HH - LL - HL) / 2",
        "interaction": "HH - HL - LH + LL"
    }
}

protocol_path = (
    PROTOCOLS / "matched_semantic_statistical_protocol.json"
)

write_json(protocol_path, protocol)

# ==========================================================
# 3. STATISTICAL UTILITIES
# ==========================================================

def paired_statistics(differences):

    d = np.asarray(differences, dtype=np.float64)

    assert d.ndim == 1
    assert len(d) == 90
    assert np.isfinite(d).all()

    n = len(d)
    observed = float(d.mean())

    indices = rng.integers(
        0, n, size=(N_BOOTSTRAP, n)
    )

    bootstrap_means = d[indices].mean(axis=1)

    lower, upper = np.percentile(
        bootstrap_means, [2.5, 97.5]
    )

    signs = rng.choice(
        [-1.0, 1.0],
        size=(N_PERMUTATION, n)
    )

    permuted_means = (signs * d).mean(axis=1)

    extreme = np.sum(
        np.abs(permuted_means)
        >= abs(observed) - 1e-12
    )

    p_value = (
        int(extreme) + 1
    ) / (N_PERMUTATION + 1)

    sd = float(d.std(ddof=1))

    return {
        "words": n,
        "effect_percentage_points": 100 * observed,
        "ci95_low_pp": 100 * float(lower),
        "ci95_high_pp": 100 * float(upper),
        "paired_standardized_effect_dz": (
            observed / sd if sd > 0 else None
        ),
        "p_value_raw": p_value,
        "positive_words": int(np.sum(d > 1e-12)),
        "negative_words": int(np.sum(d < -1e-12)),
        "zero_difference_words": int(
            np.sum(np.abs(d) <= 1e-12)
        )
    }

def holm_adjust(records):

    order = sorted(
        range(len(records)),
        key=lambda i: records[i]["p_value_raw"]
    )

    m = len(records)
    running_max = 0.0

    for rank, index in enumerate(order):

        adjusted = min(
            1.0,
            (m - rank) * records[index]["p_value_raw"]
        )

        running_max = max(running_max, adjusted)

        records[index]["p_value_holm"] = running_max
        records[index]["significant_holm"] = (
            running_max < 0.05
        )

def word_rates(method, condition, contexts, field):

    return np.array([
        np.mean([
            float(
                lookup[
                    method, condition, word, context
                ][field]
            )
            for context in contexts
        ])
        for word in words
    ], dtype=np.float64)

def factorial_effects(matrix):

    ll, lh, hl, hh = matrix

    return {
        "frequency": (hl + hh - ll - lh) / 2,
        "diversity": (lh + hh - ll - hl) / 2,
        "interaction": hh - hl - lh + ll
    }

statistics = []
word_contrasts = []
word_rate_records = []
factorial_summary = []

def register_test(
    outcome,
    scope,
    family,
    contrast,
    differences
):

    result = {
        "outcome": outcome,
        "scope": scope,
        "family": family,
        "contrast": contrast,
        **paired_statistics(differences)
    }

    statistics.append(result)

    for word, difference in zip(words, differences):

        word_contrasts.append({
            "outcome": outcome,
            "scope": scope,
            "family": family,
            "contrast": contrast,
            "word": word,
            "difference_pp": 100 * float(difference)
        })

# ==========================================================
# 4. STRICT AND INCLUSIVE SEMANTIC STATISTICS
# ==========================================================

print("\n" + "=" * 80)
print("SEMANTIC ADOPTION AND FACTORIAL TESTS")
print("=" * 80)

for outcome, field in OUTCOMES.items():

    for scope, contexts in SCOPES.items():

        matrices = {}

        for method in METHODS:

            matrices[method] = np.stack([
                word_rates(
                    method, condition, contexts, field
                )
                for condition in CONDITIONS
            ])

            for index, condition in enumerate(CONDITIONS):

                rates = matrices[method][index]

                for word, rate in zip(words, rates):

                    word_rate_records.append({
                        "outcome": outcome,
                        "scope": scope,
                        "method": method,
                        "model_condition": condition,
                        "word": word,
                        "semantic_adoption_rate": float(rate)
                    })

        # Four condition-specific method comparisons.

        for index, condition in enumerate(CONDITIONS):

            difference = (
                matrices["ICL"][index]
                - matrices["LoRA"][index]
            )

            register_test(
                outcome,
                scope,
                "direct_method",
                f"ICL_minus_LoRA_{condition}",
                difference
            )

        # Overall paired comparison across all four conditions.

        register_test(
            outcome,
            scope,
            "direct_method",
            "ICL_minus_LoRA_overall",
            matrices["ICL"].mean(axis=0)
            - matrices["LoRA"].mean(axis=0)
        )

        effects = {
            method: factorial_effects(matrices[method])
            for method in METHODS
        }

        # Three factorial effects within each method.

        for method in METHODS:

            for effect, values in effects[method].items():

                register_test(
                    outcome,
                    scope,
                    "factorial",
                    f"{method}_{effect}",
                    values
                )

                factorial_summary.append({
                    "outcome": outcome,
                    "scope": scope,
                    "method": method,
                    "effect": effect,
                    "effect_pp": 100 * float(values.mean())
                })

        # Three between-method factorial differences.

        for effect in ["frequency", "diversity", "interaction"]:

            register_test(
                outcome,
                scope,
                "factorial",
                f"ICL_minus_LoRA_{effect}",
                effects["ICL"][effect]
                - effects["LoRA"][effect]
            )

        print(outcome, "|", scope, "| 14 tests complete")

assert len(statistics) == 84
assert len(word_contrasts) == 7560
assert len(word_rate_records) == 4320
assert len(factorial_summary) == 36

# ==========================================================
# 5. HOLM MULTIPLE-COMPARISON CORRECTION
# ==========================================================

families = defaultdict(list)

for record in statistics:

    families[
        record["outcome"],
        record["scope"],
        record["family"]
    ].append(record)

assert len(families) == 12

family_summary = []

for (outcome, scope, family), records in families.items():

    expected = 5 if family == "direct_method" else 9

    assert len(records) == expected

    holm_adjust(records)

    significant = sum(
        r["significant_holm"] for r in records
    )

    family_summary.append({
        "outcome": outcome,
        "scope": scope,
        "family": family,
        "tests": len(records),
        "significant_holm": significant,
        "not_significant_holm": len(records) - significant
    })

assert all(
    0 <= r["p_value_raw"] <= r["p_value_holm"] <= 1
    for r in statistics
)

print("\nHolm correction: PASSED")
print("Statistical families:", len(families))
print("Total hypothesis tests:", len(statistics))
print(
    "Significant after Holm:",
    sum(r["significant_holm"] for r in statistics)
)

# ==========================================================
# 6. CONDITIONAL SEMANTIC PRECISION
# ==========================================================

print("\n" + "=" * 80)
print("CONDITIONAL SEMANTIC PRECISION")
print("=" * 80)

precision_results = []

def precision_counts(method, conditions, contexts, field):

    adopted = []
    correct = []

    for word in words:

        selected = [
            lookup[method, condition, word, context]
            for condition in conditions
            for context in contexts
        ]

        adopted.append(
            sum(r["adopted"] for r in selected)
        )

        correct.append(
            sum(r[field] for r in selected)
        )

    return (
        np.asarray(adopted, dtype=np.float64),
        np.asarray(correct, dtype=np.float64)
    )

condition_sets = {
    **{c: [c] for c in CONDITIONS},
    "ALL": CONDITIONS
}

for outcome, field in OUTCOMES.items():

    for scope, contexts in SCOPES.items():

        for name, conditions in condition_sets.items():

            ia, ic = precision_counts(
                "ICL", conditions, contexts, field
            )

            la, lc = precision_counts(
                "LoRA", conditions, contexts, field
            )

            assert np.all(ic <= ia)
            assert np.all(lc <= la)

            i_precision = percentage(ic.sum(), ia.sum())
            l_precision = percentage(lc.sum(), la.sum())

            indices = rng.integers(
                0, len(words),
                size=(N_BOOTSTRAP, len(words))
            )

            ia_boot = ia[indices].sum(axis=1)
            ic_boot = ic[indices].sum(axis=1)

            la_boot = la[indices].sum(axis=1)
            lc_boot = lc[indices].sum(axis=1)

            valid = (ia_boot > 0) & (la_boot > 0)

            if valid.any():

                differences = 100 * (
                    ic_boot[valid] / ia_boot[valid]
                    - lc_boot[valid] / la_boot[valid]
                )

                lower, upper = np.percentile(
                    differences, [2.5, 97.5]
                )

                lower = float(lower)
                upper = float(upper)

            else:
                lower = None
                upper = None

            difference = (
                i_precision - l_precision
                if i_precision is not None
                and l_precision is not None
                else None
            )

            precision_results.append({
                "outcome": outcome,
                "scope": scope,
                "model_condition": name,
                "icl_lexical_adoptions": int(ia.sum()),
                "icl_semantic_adoptions": int(ic.sum()),
                "icl_precision_percent": i_precision,
                "lora_lexical_adoptions": int(la.sum()),
                "lora_semantic_adoptions": int(lc.sum()),
                "lora_precision_percent": l_precision,
                "icl_minus_lora_precision_pp": difference,
                "ci95_low_pp": lower,
                "ci95_high_pp": upper,
                "valid_bootstrap_samples": int(valid.sum()),
                "analysis_type": "descriptive_conditional_ratio"
            })

assert len(precision_results) == 30

print("Conditional precision comparisons:", len(precision_results))

# ==========================================================
# 7. PAIRED SEMANTIC DISCORDANCE
# ==========================================================

discordance = []

for outcome, field in OUTCOMES.items():

    for scope, contexts in SCOPES.items():

        for condition in CONDITIONS:

            pairs = [
                (
                    lookup[
                        "ICL", condition, word, context
                    ][field],
                    lookup[
                        "LoRA", condition, word, context
                    ][field]
                )
                for word in words
                for context in contexts
            ]

            counts = Counter(pairs)

            assert sum(counts.values()) == len(pairs)

            discordance.append({
                "outcome": outcome,
                "scope": scope,
                "model_condition": condition,
                "paired_responses": len(pairs),
                "both_semantically_adopted": counts[(True, True)],
                "icl_only": counts[(True, False)],
                "lora_only": counts[(False, True)],
                "neither": counts[(False, False)]
            })

assert len(discordance) == 24

print("Paired discordance summaries:", len(discordance))

# ==========================================================
# 8. ANNOTATION PROVENANCE
# ==========================================================

print("\n" + "=" * 80)
print("ANNOTATION PROVENANCE")
print("=" * 80)

provenance = []
provenance_bounds = []

for scope, contexts in SCOPES.items():

    for method in METHODS:

        for name, conditions in condition_sets.items():

            selected = [
                r for r in rows
                if r["method"] == method
                and r["model_condition"] in conditions
                and r["context"] in contexts
            ]

            adopted = [r for r in selected if r["adopted"]]

            human = [
                r for r in adopted
                if r["semantic_annotation_type"] == "human_recorded"
            ]

            preliminary = [
                r for r in adopted
                if r["semantic_annotation_type"] == "preliminary_ai"
            ]

            assert len(human) + len(preliminary) == len(adopted)

            for annotation_type, group in [
                ("human_recorded", human),
                ("preliminary_ai", preliminary)
            ]:

                counts = Counter(
                    r["semantic_label"] for r in group
                )

                provenance.append({
                    "scope": scope,
                    "method": method,
                    "model_condition": name,
                    "annotation_type": annotation_type,
                    "total_responses": len(selected),
                    "lexically_adopted": len(adopted),
                    "annotated_responses": len(group),
                    "annotation_coverage_percent": percentage(
                        len(group), len(adopted)
                    ),
                    "correct": counts["CORRECT"],
                    "incorrect": counts["INCORRECT"],
                    "ambiguous": counts["AMBIGUOUS"],
                    "conditional_precision_percent": percentage(
                        counts["CORRECT"], len(group)
                    ),
                    "analysis_type": "descriptive_provenance_subset"
                })

            human_correct = sum(
                r["semantic_adopted"] for r in human
            )

            strict_correct = sum(
                r["semantic_adopted"] for r in selected
            )

            # Extreme bounds treating every preliminary label
            # as unresolved until human verification.

            provenance_bounds.append({
                "scope": scope,
                "method": method,
                "model_condition": name,
                "total_responses": len(selected),
                "human_recorded_correct": human_correct,
                "preliminary_responses": len(preliminary),
                "observed_strict_semantic_percent": percentage(
                    strict_correct, len(selected)
                ),
                "minimum_semantic_percent": percentage(
                    human_correct, len(selected)
                ),
                "maximum_semantic_percent": percentage(
                    human_correct + len(preliminary),
                    len(selected)
                )
            })

assert len(provenance) == 60
assert len(provenance_bounds) == 30

print("Provenance summaries:", len(provenance))
print("Human-verification uncertainty bounds:", len(provenance_bounds))

# ==========================================================
# 9. PRELIMINARY-ONLY DESCRIPTIVE COMPARISON
# ==========================================================

preliminary_comparison = []

for scope, contexts in SCOPES.items():

    for name, conditions in condition_sets.items():

        result = {
            "scope": scope,
            "model_condition": name
        }

        for method in METHODS:

            selected = [
                r for r in rows
                if r["method"] == method
                and r["context"] in contexts
                and r["model_condition"] in conditions
                and r["semantic_annotation_type"] == "preliminary_ai"
            ]

            correct = sum(
                r["semantic_adopted"] for r in selected
            )

            inclusive = sum(
                r["semantic_adopted_inclusive"] for r in selected
            )

            prefix = method.lower()

            result.update({
                f"{prefix}_preliminary_responses": len(selected),
                f"{prefix}_correct": correct,
                f"{prefix}_inclusive": inclusive,
                f"{prefix}_strict_precision_percent": percentage(
                    correct, len(selected)
                ),
                f"{prefix}_inclusive_precision_percent": percentage(
                    inclusive, len(selected)
                )
            })

        i = result["icl_strict_precision_percent"]
        l = result["lora_strict_precision_percent"]

        result["strict_precision_difference_pp"] = (
            i - l if i is not None and l is not None else None
        )

        result["analysis_type"] = (
            "descriptive_selected_preliminary_subset"
        )

        preliminary_comparison.append(result)

assert len(preliminary_comparison) == 15

# ==========================================================
# 10. AMBIGUITY SENSITIVITY
# ==========================================================

strict_lookup = {
    (r["scope"], r["family"], r["contrast"]): r
    for r in statistics
    if r["outcome"] == "strict_semantic"
}

inclusive_lookup = {
    (r["scope"], r["family"], r["contrast"]): r
    for r in statistics
    if r["outcome"] == "inclusive_semantic"
}

assert set(strict_lookup) == set(inclusive_lookup)

ambiguity_sensitivity = []

for key in sorted(strict_lookup):

    strict = strict_lookup[key]
    inclusive = inclusive_lookup[key]

    ambiguity_sensitivity.append({
        "scope": key[0],
        "family": key[1],
        "contrast": key[2],
        "strict_effect_pp": strict["effect_percentage_points"],
        "inclusive_effect_pp": inclusive["effect_percentage_points"],
        "effect_change_pp": (
            inclusive["effect_percentage_points"]
            - strict["effect_percentage_points"]
        ),
        "strict_p_holm": strict["p_value_holm"],
        "inclusive_p_holm": inclusive["p_value_holm"],
        "strict_significant": strict["significant_holm"],
        "inclusive_significant": inclusive["significant_holm"],
        "significance_consistent": (
            strict["significant_holm"]
            == inclusive["significant_holm"]
        ),
        "direction_consistent": bool(
            np.sign(strict["effect_percentage_points"])
            == np.sign(inclusive["effect_percentage_points"])
        )
    })

assert len(ambiguity_sensitivity) == 42

# ==========================================================
# 11. KEY RESULTS
# ==========================================================

print("\n" + "=" * 80)
print("PRIMARY STRICT SEMANTIC RESULTS — SHIPPING")
print("=" * 80)

def print_test(record):

    print(
        f'{record["contrast"]:48s}',
        f'{record["effect_percentage_points"]:+8.3f} pp',
        f'CI [{record["ci95_low_pp"]:+.3f},',
        f'{record["ci95_high_pp"]:+.3f}]',
        f'p_Holm={record["p_value_holm"]:.6f}',
        "|",
        "SIGNIFICANT" if record["significant_holm"]
        else "NOT SIGNIFICANT"
    )

for record in statistics:

    if (
        record["outcome"] == "strict_semantic"
        and record["scope"] == "shipping"
    ):
        print_test(record)

print("\n" + "=" * 80)
print("POOLED STRICT SEMANTIC RESULTS")
print("=" * 80)

for record in statistics:

    if (
        record["outcome"] == "strict_semantic"
        and record["scope"] == "pooled"
    ):
        print_test(record)

print("\n" + "=" * 80)
print("POOLED INCLUSIVE SEMANTIC RESULTS")
print("=" * 80)

for record in statistics:

    if (
        record["outcome"] == "inclusive_semantic"
        and record["scope"] == "pooled"
    ):
        print_test(record)

print("\nOVERALL CONDITIONAL PRECISION")

for record in precision_results:

    if (
        record["scope"] == "pooled"
        and record["model_condition"] == "ALL"
    ):
        print(json.dumps(record, indent=2))

print("\nOVERALL ANNOTATION PROVENANCE")

for record in provenance:

    if (
        record["scope"] == "pooled"
        and record["model_condition"] == "ALL"
    ):
        print(json.dumps(record, indent=2))

print("\nSTATISTICAL FAMILY SUMMARY")

for record in family_summary:

    print(
        record["outcome"],
        "|", record["scope"],
        "|", record["family"],
        "| significant:",
        f'{record["significant_holm"]}/{record["tests"]}'
    )

# ==========================================================
# 12. EXPORT ALL RESULTS
# ==========================================================

outputs = {
    "matched_semantic_statistics.csv": statistics,
    "matched_semantic_word_contrasts.csv": word_contrasts,
    "matched_semantic_word_rates.csv": word_rate_records,
    "matched_semantic_factorial_summary.csv": factorial_summary,
    "matched_semantic_statistical_family_summary.csv": family_summary,
    "matched_semantic_conditional_precision.csv": precision_results,
    "matched_semantic_discordance.csv": discordance,
    "matched_semantic_annotation_provenance.csv": provenance,
    "matched_semantic_provenance_bounds.csv": provenance_bounds,
    "matched_semantic_preliminary_only_summary.csv": preliminary_comparison,
    "matched_semantic_ambiguity_sensitivity.csv": ambiguity_sensitivity
}

output_checksums = {}
output_counts = {}

for filename, records in outputs.items():

    path = RESULTS / filename

    write_csv(path, records)

    with path.open(newline="") as f:
        saved = list(csv.DictReader(f))

    assert len(saved) == len(records), filename

    relative = str(path.relative_to(ROOT))

    output_checksums[relative] = sha256(path)
    output_counts[relative] = len(records)

    print(filename, "|", len(records), "rows | SAVED")

# ==========================================================
# 13. FINAL REPRODUCIBILITY AUDIT
# ==========================================================

assert sha256(SOURCE) == protocol["source_sha256"]

assert sha256(AUDIT_PATH) == protocol["merge_audit_sha256"]

for relative, expected in audit["output_checksums"].items():

    assert sha256(ROOT / relative) == expected

for relative, expected in output_checksums.items():

    assert sha256(ROOT / relative) == expected

assert sum(
    r["positive_words"]
    + r["negative_words"]
    + r["zero_difference_words"]
    for r in statistics
) == 84 * 90

strict_tests = [
    r for r in statistics
    if r["outcome"] == "strict_semantic"
]

inclusive_tests = [
    r for r in statistics
    if r["outcome"] == "inclusive_semantic"
]

assert len(strict_tests) == 42
assert len(inclusive_tests) == 42

significant_tests = sum(
    r["significant_holm"] for r in statistics
)

final_audit = {
    "step": 171,
    "source_sha256": sha256(SOURCE),
    "semantic_merge_audit_sha256": sha256(AUDIT_PATH),
    "statistical_protocol_sha256": sha256(protocol_path),
    "unique_words": 90,
    "total_responses": 1620,
    "lexical_adoptions": 803,
    "strict_semantic_adoptions": 581,
    "inclusive_semantic_adoptions": 715,
    "human_recorded_responses": 63,
    "preliminary_responses": 740,
    "pending_human_review_cases": 729,
    "semantic_annotation_status": "mixed_human_preliminary",
    "statistical_tests_completed": len(statistics),
    "strict_semantic_tests": len(strict_tests),
    "inclusive_semantic_tests": len(inclusive_tests),
    "statistical_families": len(families),
    "significant_tests": significant_tests,
    "not_significant_tests": len(statistics) - significant_tests,
    "strict_significant_tests": sum(
        r["significant_holm"] for r in strict_tests
    ),
    "inclusive_significant_tests": sum(
        r["significant_holm"] for r in inclusive_tests
    ),
    "word_contrast_records": len(word_contrasts),
    "word_rate_records": len(word_rate_records),
    "conditional_precision_comparisons": len(precision_results),
    "discordance_summaries": len(discordance),
    "annotation_provenance_summaries": len(provenance),
    "provenance_uncertainty_bounds": len(provenance_bounds),
    "preliminary_only_summaries": len(preliminary_comparison),
    "ambiguity_sensitivity_comparisons": len(ambiguity_sensitivity),
    "bootstrap_iterations": N_BOOTSTRAP,
    "permutation_iterations": N_PERMUTATION,
    "seed": SEED,
    "output_counts": output_counts,
    "output_checksums": output_checksums,
    "script_sha256": sha256(Path(__file__)),
    "numpy_version": np.__version__,
    "new_training": False,
    "new_inference": False,
    "git_commit": False,
    "git_push": False,
    "runtime_seconds": round(time.time() - START, 3),
    "status": "matched_semantic_statistics_complete"
}

final_audit_path = (
    PROTOCOLS / "matched_semantic_statistics_audit.json"
)

write_json(final_audit_path, final_audit)

print("\n" + "=" * 80)
print("FINAL VALIDATION")
print("=" * 80)

print("Source checksums: PASSED")
print("Output checksums: PASSED")
print("Unique words: 90/90")
print("Behavioral responses: 1620/1620")
print("Strict semantic tests: 42/42")
print("Inclusive semantic tests: 42/42")
print("Total statistical tests: 84/84")
print("Holm correction families: 12/12")
print("Significant tests:", significant_tests)
print("Non-significant tests:", 84 - significant_tests)
print("Word-level contrasts: 7560/7560")
print("Word-level rates: 4320/4320")
print("Conditional precision comparisons: 30/30")
print("Paired discordance summaries: 24/24")
print("Annotation provenance summaries: 60/60")
print("Provenance uncertainty bounds: 30/30")
print("Preliminary-only summaries: 15/15")
print("Ambiguity sensitivity comparisons: 42/42")
print("Result files:", len(output_checksums))
print("New training: False")
print("New inference: False")
print("Git commit: False")
print("Git push: False")
print("Runtime:", final_audit["runtime_seconds"], "seconds")
print("Protocol:", protocol_path)
print("Audit:", final_audit_path)

print("\nSTEP 171 COMPLETE")
