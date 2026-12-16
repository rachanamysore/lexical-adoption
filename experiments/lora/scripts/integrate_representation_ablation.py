import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np

ROOT = Path("experiments/lora/results")
P3 = ROOT / "phase3"
P4 = ROOT / "phase4"

CONDITIONS = [
    "low_freq_low_div",
    "low_freq_high_div",
    "high_freq_low_div",
    "high_freq_high_div"
]

INTERVENTIONS = [
    "full_adapter",
    "layer_21_disabled",
    "layer_24_disabled",
    "global_up_disabled",
    "global_gate_disabled",
    "all_adapters_disabled"
]

def read_jsonl(path):
    with path.open() as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]

def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()

def mean(values):
    values = list(values)
    assert values
    result = float(np.mean(values))
    assert np.isfinite(result)
    return result

paths = {
    "baseline":
        P3 / "lora_full_adapter_baseline_scores.jsonl",
    "layer":
        P3 / "lora_layer_ablation_scores.jsonl",
    "projection":
        P3 / "lora_projection_ablation_scores.jsonl",
    "specificity":
        P3 / "lora_specificity_contrasts.csv",
    "generation":
        P3 / "lora_free_generation_scores.jsonl",
    "semantic":
        P3 / "lora_generation_semantic_scores.jsonl",
    "alignment":
        P4 / "lora_semantic_alignment_by_word.csv"
}

baseline = read_jsonl(paths["baseline"])
layer = read_jsonl(paths["layer"])
projection = read_jsonl(paths["projection"])
specificity = read_csv(paths["specificity"])
generation = read_jsonl(paths["generation"])
semantic = read_jsonl(paths["semantic"])
alignment = read_csv(paths["alignment"])

assert len(baseline) == 420
assert len(layer) == 2688
assert len(projection) == 4704
assert len(specificity) == 960
assert len(generation) == 4500
assert len(semantic) == 4500
assert len(alignment) == 50400

print("Source record counts: PASSED")

def generation_key(r):
    return (
        r["model_condition"],
        r["intervention"],
        r["prompt_id"]
    )

generation_lookup = {
    generation_key(r): r
    for r in generation
}

semantic_lookup = {
    generation_key(r): r
    for r in semantic
}

assert len(generation_lookup) == 4500
assert len(semantic_lookup) == 4500
assert set(generation_lookup) == set(semantic_lookup)

for key, row in semantic_lookup.items():

    original = generation_lookup[key]

    for field in [
        "word", "meaning", "context",
        "prompt", "response", "adopted"
    ]:
        assert row[field] == original[field]

    assert row["semantic_adopted"] == (
        row["semantic_label"] == "CORRECT"
    )

    if not row["adopted"]:
        assert not row["semantic_adopted"]

print("Generation–semantic correspondence: PASSED")

word_meanings = defaultdict(set)

for row in generation:
    word_meanings[row["word"]].add(row["meaning"])

assert len(word_meanings) == 90
assert all(
    len(v) == 1
    for v in word_meanings.values()
)

word_groups = {}

for row in alignment:

    word = row["word"]
    group = row["word_group"]

    if word in word_groups:
        assert word_groups[word] == group

    word_groups[word] = group

assert set(word_groups) == set(word_meanings)

assert Counter(word_groups.values()) == {
    "discovery": 50,
    "specificity_control": 40
}

discovery_words = {
    w for w, g in word_groups.items()
    if g == "discovery"
}

specificity_words = {
    w for w, g in word_groups.items()
    if g == "specificity_control"
}

for dataset in [baseline, layer, projection]:
    assert {
        r["word"] for r in dataset
    } == discovery_words

assert {
    r["word"] for r in specificity
} == specificity_words

print("Vocabulary split correspondence: PASSED")

for dataset in [baseline, layer, projection]:
    for row in dataset:
        assert row["meaning"] in word_meanings[
            row["word"]
        ]

# Validate original successful-prefix identities.

baseline_lookup = {}

for row in baseline:

    key = (
        row["model_condition"],
        row["original_eval_row_index"]
    )

    assert key not in baseline_lookup
    baseline_lookup[key] = row

assert len(baseline_lookup) == 420

for dataset in [layer, projection]:

    for row in dataset:

        key = (
            row["model_condition"],
            row["original_eval_row_index"]
        )

        original = baseline_lookup[key]

        assert row["word"] == original["word"]
        assert row["meaning"] == original["meaning"]
        assert row["context"] == original["context"]

        assert abs(
            row["full_log_probability"]
            - original["sequence_log_prob"]
        ) <= 1e-5

        assert abs(
            row["normalized_ablation_effect"]
            - row["ablation_effect"]
              / row["target_token_count"]
        ) <= 1e-8

print("Successful-prefix correspondence: PASSED")

# Group all repeated observations by word.

gen_groups = defaultdict(list)
base_groups = defaultdict(list)
layer_groups = defaultdict(list)
projection_groups = defaultdict(list)
specificity_lookup = {}
alignment_lookup = {}

for row in semantic:

    key = (
        row["model_condition"],
        row["word"],
        row["intervention"]
    )

    gen_groups[key].append(row)

for row in baseline:

    base_groups[
        row["model_condition"],
        row["word"]
    ].append(row)

for row in layer:

    layer_groups[
        row["model_condition"],
        row["word"],
        row["ablated_layer"]
    ].append(row)

for row in projection:

    projection_groups[
        row["model_condition"],
        row["word"],
        row["scope"],
        row["projection"]
    ].append(row)

for row in specificity:

    key = (
        row["model_condition"],
        row["word"],
        row["intervention"]
    )

    assert key not in specificity_lookup
    specificity_lookup[key] = row

for row in alignment:

    key = (
        row["model_condition"],
        row["word"],
        row["probe_family"],
        row["pooling"],
        int(row["layer"])
    )

    assert key not in alignment_lookup
    alignment_lookup[key] = row

assert len(alignment_lookup) == 50400
assert len(specificity_lookup) == 960

for group in gen_groups.values():
    assert len(group) == 2
    assert len({
        r["prompt_id"] for r in group
    }) == 2

assert len(gen_groups) == 2250

print("Word-level grouping: PASSED")

records = []

METRICS = [
    "delta_related_alignment",
    "delta_meaning_alignment",
    "delta_reference_matched_alignment",
    "delta_meaning_matched_alignment",
    "delta_invented_matched_alignment",
    "delta_cosine_related",
    "delta_cosine_meaning",
    "delta_mean_control_cosine"
]

for condition in CONDITIONS:

    print("\nIntegrating:", condition)

    for word in sorted(word_groups):

        group = word_groups[word]

        row = {
            "model_condition": condition,
            "word": word,
            "meaning": next(iter(word_meanings[word])),
            "word_group": group,
            "frequency": int(
                condition.startswith("high_freq")
            ),
            "diversity": int(
                condition.endswith("high_div")
            )
        }

        # Behavioral outcomes.

        full = gen_groups[
            condition, word, "full_adapter"
        ]

        full_lookup = {
            r["prompt_id"]: r for r in full
        }

        base = gen_groups[
            "BASE", word, "base_model"
        ]

        assert {
            r["prompt_id"] for r in base
        } == set(full_lookup)

        row["base_lexical_adoption_rate"] = mean(
            int(r["adopted"]) for r in base
        )

        for intervention in INTERVENTIONS:

            responses = gen_groups[
                condition, word, intervention
            ]

            assert {
                r["prompt_id"] for r in responses
            } == set(full_lookup)

            for r in responses:

                original = full_lookup[
                    r["prompt_id"]
                ]

                assert r["prompt"] == original["prompt"]
                assert r["meaning"] == original["meaning"]
                assert r["context"] == original["context"]

                assert r["full_adapter_adopted"] == (
                    original["adopted"]
                )

            lexical = mean(
                int(r["adopted"])
                for r in responses
            )

            correct = mean(
                int(r["semantic_adopted"])
                for r in responses
            )

            row[f"{intervention}_lexical_rate"] = lexical

            row[
                f"{intervention}_semantic_rate_preliminary"
            ] = correct

            row[
                f"{intervention}_ambiguous_count"
            ] = sum(
                r["semantic_label"] == "AMBIGUOUS"
                for r in responses
            )

            row[
                f"{intervention}_human_label_count"
            ] = sum(
                r["semantic_annotation_source"]
                == "existing_human_annotation"
                for r in responses
            )

            row[
                f"{intervention}_preliminary_label_count"
            ] = sum(
                r["semantic_annotation_source"]
                == "ai_assisted_preliminary"
                for r in responses
            )

            row[
                f"{intervention}_lexical_reduction"
            ] = (
                mean(int(r["adopted"]) for r in full)
                - lexical
            )

            row[
                f"{intervention}_semantic_reduction_preliminary"
            ] = (
                mean(
                    int(r["semantic_adopted"])
                    for r in full
                )
                - correct
            )

            row[f"{intervention}_lost_count"] = sum(
                full_lookup[r["prompt_id"]]["adopted"]
                and not r["adopted"]
                for r in responses
            )

            row[f"{intervention}_gained_count"] = sum(
                not full_lookup[r["prompt_id"]]["adopted"]
                and r["adopted"]
                for r in responses
            )

        # Successful-prefix probability scores.

        cases = base_groups.get(
            (condition, word), []
        )

        row["successful_prefix_count"] = len(cases)

        row["prefix_logprob_gain_per_token"] = (
            mean(
                r["log_probability_gain_vs_base"]
                / r["target_token_count"]
                for r in cases
            )
            if cases else None
        )

        row["full_prefix_mean_token_logprob"] = (
            mean(
                r["mean_token_log_prob"]
                for r in cases
            )
            if cases else None
        )

        # Layer-specific causal effects.

        for l in range(20, 28):

            cases_l = layer_groups.get(
                (condition, word, l), []
            )

            assert len(cases_l) == len(cases)

            assert {
                r["original_eval_row_index"]
                for r in cases_l
            } == {
                r["original_eval_row_index"]
                for r in cases
            }

            row[f"layer_{l}_normalized_ablation"] = (
                mean(
                    r["normalized_ablation_effect"]
                    for r in cases_l
                )
                if cases_l else None
            )

        # Projection-specific causal effects.

        for scope in [
            "all_adapted_layers", "layer_21"
        ]:

            for proj in [
                "q_proj", "k_proj", "v_proj",
                "o_proj", "gate_proj",
                "up_proj", "down_proj"
            ]:

                cases_p = projection_groups.get(
                    (condition, word, scope, proj),
                    []
                )

                assert len(cases_p) == len(cases)

                assert {
                    r["original_eval_row_index"]
                    for r in cases_p
                } == {
                    r["original_eval_row_index"]
                    for r in cases
                }

                row[
                    f"{scope}_{proj}_normalized_ablation"
                ] = (
                    mean(
                        r["normalized_ablation_effect"]
                        for r in cases_p
                    )
                    if cases_p else None
                )

        # Specificity-control causal outcomes.

        for intervention in INTERVENTIONS:

            control = specificity_lookup.get(
                (condition, word, intervention)
            )

            assert (control is not None) == (
                group == "specificity_control"
            )

            for metric in [
                "correct_effect",
                "unrelated_effect",
                "english_effect",
                "lexical_specificity",
                "invented_vs_english_specificity"
            ]:

                row[
                    f"specificity_{intervention}_{metric}"
                ] = (
                    float(control[metric])
                    if control else None
                )

        # Semantic representation outcomes.

        for family in ["neutral", "contextual"]:

            for pooling in [
                "last_target_token",
                "mean_target_tokens"
            ]:

                for l in range(20, 28):

                    rep = alignment_lookup[
                        condition, word,
                        family, pooling, l
                    ]

                    assert rep["word_group"] == group

                    for metric in METRICS:

                        value = rep[metric]

                        row[
                            f"{family}_{pooling}_"
                            f"layer_{l}_{metric}"
                        ] = (
                            float(value)
                            if value != "" else None
                        )

        records.append(row)

assert len(records) == 360

assert len({
    (r["model_condition"], r["word"])
    for r in records
}) == 360

assert Counter(
    r["word_group"] for r in records
) == {
    "discovery": 200,
    "specificity_control": 160
}

assert sum(
    r["successful_prefix_count"]
    for r in records
) == 336

assert all(
    (r["successful_prefix_count"] > 0)
    == (r["word_group"] == "discovery")
    for r in records
)

assert all(
    r["base_lexical_adoption_rate"] == 0
    for r in records
)

assert all(
    r["all_adapters_disabled_lexical_rate"] == 0
    for r in records
)

assert all(
    r["all_adapters_disabled_semantic_rate_preliminary"]
    == 0
    for r in records
)

# Reproduce previously verified behavioral totals.

expected_lexical = {
    "full_adapter": 313,
    "layer_21_disabled": 81,
    "layer_24_disabled": 199,
    "global_up_disabled": 5,
    "global_gate_disabled": 3,
    "all_adapters_disabled": 0
}

expected_semantic = {
    "full_adapter": 223,
    "layer_21_disabled": 58,
    "layer_24_disabled": 147,
    "global_up_disabled": 2,
    "global_gate_disabled": 3,
    "all_adapters_disabled": 0
}

print("\nBEHAVIORAL REPRODUCTION")
print("=" * 70)

for intervention in INTERVENTIONS:

    lexical = int(sum(
        2 * r[f"{intervention}_lexical_rate"]
        for r in records
    ))

    correct = int(sum(
        2 * r[
            f"{intervention}_semantic_rate_preliminary"
        ]
        for r in records
    ))

    assert lexical == expected_lexical[intervention]
    assert correct == expected_semantic[intervention]

    print(
        intervention,
        "| Lexical:", lexical,
        "| Semantic:", correct
    )

for row in records:

    assert set(row) == set(records[0])

    for value in row.values():

        if isinstance(value, float):
            assert np.isfinite(value)

output = (
    P4 / "lora_integrated_word_condition_dataset.csv"
)

with output.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(records[0])
    )

    writer.writeheader()
    writer.writerows(records)

print("\nDATASET COVERAGE")
print("=" * 70)

for condition in CONDITIONS:

    subset = [
        r for r in records
        if r["model_condition"] == condition
    ]

    print("\nMODEL:", condition)

    print("Words:", len(subset))

    print(
        "Discovery:",
        sum(
            r["word_group"] == "discovery"
            for r in subset
        )
    )

    print(
        "Specificity:",
        sum(
            r["word_group"] == "specificity_control"
            for r in subset
        )
    )

    print(
        "Full lexical adoption:",
        round(
            100 * mean(
                r["full_adapter_lexical_rate"]
                for r in subset
            ), 4
        )
    )

    print(
        "Full semantic adoption:",
        round(
            100 * mean(
                r["full_adapter_semantic_rate_preliminary"]
                for r in subset
            ), 4
        )
    )

    print(
        "Layer 21 alignment change:",
        round(
            mean(
                r[
                    "neutral_last_target_token_"
                    "layer_21_delta_related_alignment"
                ]
                for r in subset
            ), 8
        )
    )

    print(
        "Layer 22 alignment change:",
        round(
            mean(
                r[
                    "neutral_last_target_token_"
                    "layer_22_delta_related_alignment"
                ]
                for r in subset
            ), 8
        )
    )

audit = {
    "step": 136,
    "unique_words": 90,
    "adapter_conditions": CONDITIONS,
    "integrated_records": len(records),
    "dataset_columns": len(records[0]),
    "discovery_records": 200,
    "specificity_records": 160,
    "successful_prefix_observations": 336,
    "behavioral_responses_per_word_condition": 2,
    "representation_layers": list(range(20, 28)),
    "probe_families": ["neutral", "contextual"],
    "pooling_methods": [
        "last_target_token",
        "mean_target_tokens"
    ],
    "representation_metrics": METRICS,
    "lexical_totals_reproduced": expected_lexical,
    "semantic_totals_reproduced": expected_semantic,
    "semantic_annotation_status":
        "mixed_existing_human_and_preliminary",
    "aggregation_unit": "word_condition",
    "missing_inapplicable_values_preserved": True,
    "source_checksums": {
        name: sha256(path)
        for name, path in paths.items()
    },
    "output_sha256": sha256(output),
    "statistical_tests_performed": False,
    "new_training_performed": False,
    "status": "integrated_dataset_complete"
}

audit_path = (
    P4 / "lora_integrated_dataset_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

print("\nFINAL VALIDATION")
print("=" * 70)

for key, value in audit.items():

    if key != "source_checksums":
        print(key, ":", value)

print("\nSaved:", output)
print("Saved:", audit_path)

print("STEP 136 COMPLETE")
