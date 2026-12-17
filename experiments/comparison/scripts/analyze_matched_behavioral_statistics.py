from pathlib import Path
from collections import Counter
import hashlib
import json
import csv
import numpy as np
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOLS = ROOT / "protocols"

SOURCE = RESULTS / "matched_behavioral_scores.jsonl"
AUDIT = PROTOCOLS / "matched_behavioral_generation_audit.json"

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

source_audit = json.loads(AUDIT.read_text())

assert source_audit["status"] == (
    "matched_behavioral_generation_complete"
)

assert sha256(SOURCE) == source_audit[
    "output_checksums"
][SOURCE.name]

rows = [
    json.loads(line)
    for line in SOURCE.read_text().splitlines()
    if line.strip()
]

assert len(rows) == 1620

CONDITIONS = [
    "low_freq_low_div",
    "low_freq_high_div",
    "high_freq_low_div",
    "high_freq_high_div"
]

SCOPES = {
    "shipping": ["shipping"],
    "community_events": ["community events"],
    "pooled": ["shipping", "community events"]
}

METHODS = ["LoRA", "ICL"]

B = 10000
P = 10000
SEED = 42

words = sorted({
    row["word"] for row in rows
})

assert len(words) == 90

lookup = {}

for row in rows:

    key = (
        row["method"],
        row["model_condition"],
        row["word"],
        row["context"]
    )

    assert key not in lookup

    lookup[key] = float(row["adopted"])

assert len(lookup) == 1620

print("=" * 75)
print("STEP 169 — MATCHED BEHAVIORAL STATISTICS")
print("=" * 75)

print("Source checksum: PASSED")
print("Matched responses:", len(rows))
print("Independent aggregation units:", len(words))

protocol = {
    "step": 169,
    "source_sha256": sha256(SOURCE),
    "analysis_timing": (
        "Specified after descriptive generation results "
        "and before these inferential calculations"
    ),
    "primary_context": "shipping",
    "secondary_contexts": [
        "community_events",
        "pooled"
    ],
    "methods": METHODS,
    "conditions": CONDITIONS,
    "aggregation_unit": "invented_word",
    "bootstrap_resamples": B,
    "sign_flip_resamples": P,
    "seed": SEED,
    "confidence_level": 0.95,
    "test_direction": "two_sided",
    "method_contrast": "ICL_minus_LoRA",
    "factorial_contrasts": {
        "frequency": "(HL + HH - LL - LH) / 2",
        "diversity": "(LH + HH - LL - HL) / 2",
        "interaction": "HH - HL - LH + LL"
    },
    "multiple_comparison_control": (
        "Holm separately within each scope "
        "for method and factorial families"
    ),
    "planned_tests": 39,
    "interpretation": (
        "Paired comparisons conditional on fixed models, "
        "exposure protocols and evaluation prompts; "
        "not randomized training-method assignment"
    )
}

protocol_path = (
    PROTOCOLS / "matched_behavioral_statistical_protocol.json"
)

if protocol_path.exists():

    assert json.loads(
        protocol_path.read_text()
    ) == protocol

else:

    protocol_path.write_text(
        json.dumps(protocol, indent=2) + "\n"
    )

print("Statistical protocol: FROZEN")

rng = np.random.default_rng(SEED)

bootstrap_indices = rng.integers(
    0, len(words),
    size=(B, len(words))
)

signs = rng.choice(
    [-1, 1],
    size=(P, len(words))
)

statistics = []
word_contrasts = []
word_rates = []
discordance = []

def calculate(
    scope,
    family,
    name,
    values
):

    values = np.asarray(
        values, dtype=np.float64
    )

    assert values.shape == (90,)
    assert np.isfinite(values).all()

    observed = float(values.mean())

    bootstrap = values[
        bootstrap_indices
    ].mean(axis=1)

    ci_low, ci_high = np.quantile(
        bootstrap,
        [0.025, 0.975]
    )

    null = (
        signs * values
    ).mean(axis=1)

    p_value = (
        1 + np.sum(
            np.abs(null)
            >= abs(observed) - 1e-12
        )
    ) / (P + 1)

    sd = float(values.std(ddof=1))

    dz = observed / sd if sd > 0 else None

    statistics.append({
        "scope": scope,
        "family": family,
        "contrast": name,
        "words": len(values),
        "effect_percentage_points": 100 * observed,
        "ci95_low_pp": 100 * float(ci_low),
        "ci95_high_pp": 100 * float(ci_high),
        "paired_standardized_effect_dz": dz,
        "p_value_raw": float(p_value),
        "positive_words": int(
            np.sum(values > 1e-12)
        ),
        "negative_words": int(
            np.sum(values < -1e-12)
        ),
        "zero_difference_words": int(
            np.sum(np.abs(values) <= 1e-12)
        )
    })

    for word, value in zip(words, values):

        word_contrasts.append({
            "scope": scope,
            "family": family,
            "contrast": name,
            "word": word,
            "effect": float(value)
        })

def factorial(matrix):

    LL, LH, HL, HH = matrix

    return {
        "frequency": (
            HL + HH - LL - LH
        ) / 2,

        "diversity": (
            LH + HH - LL - HL
        ) / 2,

        "interaction": HH - HL - LH + LL
    }

for scope, contexts in SCOPES.items():

    data = {}

    for method in METHODS:

        matrix = []

        for condition in CONDITIONS:

            values = np.array([
                np.mean([
                    lookup[
                        method,
                        condition,
                        word,
                        context
                    ]
                    for context in contexts
                ])
                for word in words
            ])

            matrix.append(values)

            for word, value in zip(words, values):

                word_rates.append({
                    "scope": scope,
                    "method": method,
                    "model_condition": condition,
                    "word": word,
                    "adoption_rate": float(value)
                })

        data[method] = np.array(matrix)

    for i, condition in enumerate(CONDITIONS):

        calculate(
            scope,
            "method_comparison",
            "ICL_minus_LoRA_" + condition,
            data["ICL"][i] - data["LoRA"][i]
        )

        pairs = Counter(
            (
                int(lookup[
                    "LoRA", condition, word, context
                ]),
                int(lookup[
                    "ICL", condition, word, context
                ])
            )
            for word in words
            for context in contexts
        )

        discordance.append({
            "scope": scope,
            "model_condition": condition,
            "matched_prompts": sum(pairs.values()),
            "both_adopted": pairs[(1, 1)],
            "icl_only": pairs[(0, 1)],
            "lora_only": pairs[(1, 0)],
            "neither_adopted": pairs[(0, 0)]
        })

    factors = {
        method: factorial(data[method])
        for method in METHODS
    }

    for effect in [
        "frequency",
        "diversity",
        "interaction"
    ]:

        for method in METHODS:

            calculate(
                scope,
                "factorial_comparison",
                method + "_" + effect,
                factors[method][effect]
            )

        calculate(
            scope,
            "factorial_comparison",
            "ICL_minus_LoRA_" + effect,
            factors["ICL"][effect]
            - factors["LoRA"][effect]
        )

assert len(statistics) == 39
assert len(word_contrasts) == 3510
assert len(discordance) == 12

for scope in SCOPES:

    for family in [
        "method_comparison",
        "factorial_comparison"
    ]:

        subset = [
            r for r in statistics
            if r["scope"] == scope
            and r["family"] == family
        ]

        expected = (
            4 if family == "method_comparison"
            else 9
        )

        assert len(subset) == expected

        reject, corrected, _, _ = multipletests(
            [r["p_value_raw"] for r in subset],
            alpha=0.05,
            method="holm"
        )

        for row, significant, adjusted in zip(
            subset, reject, corrected
        ):

            row["p_value_holm"] = float(adjusted)
            row["significant_holm"] = bool(significant)

for scope in SCOPES:

    print("\n" + "=" * 75)
    print("ANALYSIS SCOPE:", scope)
    print("=" * 75)

    for row in statistics:

        if row["scope"] != scope:
            continue

        print(
            f'{row["contrast"]:45s} | '
            f'{row["effect_percentage_points"]:+7.2f} pp | '
            f'CI [{row["ci95_low_pp"]:+.2f}, '
            f'{row["ci95_high_pp"]:+.2f}] | '
            f'p Holm={row["p_value_holm"]:.5f} | '
            f'Sig={row["significant_holm"]}'
        )

outputs = {
    "matched_behavioral_statistics.csv": statistics,
    "matched_behavioral_word_contrasts.csv": word_contrasts,
    "matched_behavioral_word_rates.csv": word_rates,
    "matched_behavioral_discordance.csv": discordance
}

for name, records in outputs.items():

    write_csv(
        RESULTS / name,
        records
    )

audit = {
    "step": 169,
    "source_sha256": sha256(SOURCE),
    "protocol_sha256": sha256(protocol_path),
    "unique_words": 90,
    "behavioral_records": len(rows),
    "tests_completed": len(statistics),
    "comparison_families": 6,
    "significant_tests": sum(
        r["significant_holm"]
        for r in statistics
    ),
    "word_contrasts": len(word_contrasts),
    "discordance_records": len(discordance),
    "output_checksums": {
        name: sha256(RESULTS / name)
        for name in outputs
    },
    "script_sha256": sha256(Path(__file__)),
    "new_training_performed": False,
    "new_inference_performed": False,
    "status": "matched_behavioral_statistics_complete"
}

audit_path = (
    PROTOCOLS / "matched_behavioral_statistics_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

print("\n" + "=" * 75)
print("FINAL VALIDATION")
print("=" * 75)

print("Source checksum: PASSED")
print("Statistical protocol: FROZEN")
print("Unique words: 90")
print("Matched responses: 1620")
print("Analysis scopes: 3")
print("Comparison families: 6")
print("Statistical tests: 39/39")
print("Word-level contrasts: 3510/3510")
print("Paired discordance records: 12/12")
print("Significant tests:", audit["significant_tests"])
print("Bootstrap resamples: 10000")
print("Sign-flip resamples: 10000")
print("Holm correction: APPLIED")
print("New training: False")
print("New inference: False")
print("Git push performed: False")
print("Audit:", audit_path)

print("\nSTEP 169 COMPLETE")
