import gc
import json
import csv
import math
from pathlib import Path
from statistics import mean
from collections import defaultdict

import mlx.core as mx
from mlx_lm import load

from score_prefix_mlx import score_target

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

root = Path("experiments/lora/results")
out = root / "phase3"

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

successful = read_jsonl(
    root / "phase2/lora_successful_prefixes_tokenized.jsonl"
)

failures = read_jsonl(
    root / "phase1/lora_non_adoption_cases.jsonl"
)

discovery_words = {
    r["word"] for r in successful
}

all_words = discovery_words | {
    r["word"] for r in failures
}

heldout_words = sorted(
    all_words - discovery_words
)

assert len(discovery_words) == 50
assert len(all_words) == 90
assert len(heldout_words) == 40

print("Discovery words:", len(discovery_words))
print("Held-out words:", len(heldout_words))

selected = {}

for r in sorted(
    failures,
    key=lambda x: x["original_eval_row_index"]
):
    if (
        r["word"] in heldout_words
        and r["condition"] == "BASE"
        and r["word"] not in selected
    ):
        selected[r["word"]] = r

assert len(selected) == 40

conditions = [
    "low_freq_low_div",
    "low_freq_high_div",
    "high_freq_low_div",
    "high_freq_high_div"
]

print("\nPREPARING MATCHED TARGETS")

base_model, tokenizer = load(MODEL)

base_model.eval()

def tokenize(prompt, target):

    prefix_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True
    )

    continuation = target

    prefix_ids = tokenizer.encode(
        prefix_text,
        add_special_tokens=False
    )

    full_ids = tokenizer.encode(
        prefix_text + continuation,
        add_special_tokens=False
    )

    if full_ids[:len(prefix_ids)] != prefix_ids:
        return None

    target_ids = full_ids[len(prefix_ids):]

    if not target_ids:
        return None

    if tokenizer.decode(target_ids) != continuation:
        return None

    return {
        "prefix_token_ids": prefix_ids,
        "target_token_ids": target_ids,
        "target_token_count": len(target_ids)
    }

cases = []

for word in heldout_words:

    r = selected[word]

    prompt = r["prompt"]
    meaning = r["meaning"]

    correct = tokenize(prompt, word)

    assert correct is not None, word

    candidates = []

    for donor in heldout_words:

        if donor == word:
            continue

        if (
            selected[donor]["meaning"].strip().lower()
            == meaning.strip().lower()
        ):
            continue

        encoded = tokenize(prompt, donor)

        if encoded is None:
            continue

        distance = abs(
            encoded["target_token_count"]
            - correct["target_token_count"]
        )

        candidates.append(
            (distance, donor, encoded)
        )

    assert candidates, word

    candidates.sort(
        key=lambda x: (x[0], x[1])
    )

    distance, donor, unrelated = candidates[0]

    english = tokenize(prompt, meaning)

    assert english is not None, meaning

    targets = [
        ("correct_invented", word, correct),
        ("unrelated_invented", donor, unrelated),
        ("english_meaning", meaning, english)
    ]

    for target_type, target, encoded in targets:

        cases.append({
            "case_id": f"{word}_{target_type}",
            "word": word,
            "meaning": meaning,
            "context": r["context"],
            "prompt": prompt,
            "target_type": target_type,
            "target": target,
            "donor_word": donor,
            "donor_meaning": selected[donor]["meaning"],
            "donor_token_length_difference": distance,
            "original_eval_row_index":
                r["original_eval_row_index"],
            "prefix_type": "empty_response_prefix",
            **encoded
        })

assert len(cases) == 120

assert len({
    r["case_id"] for r in cases
}) == 120

case_path = out / "lora_specificity_control_cases.jsonl"

with case_path.open("w") as f:
    for r in cases:
        f.write(json.dumps(r) + "\n")

print("Prepared scoring cases:", len(cases))

print(
    "Exact invented-target token-length matches:",
    sum(
        r["donor_token_length_difference"] == 0
        for r in cases
        if r["target_type"] == "correct_invented"
    ),
    "/ 40"
)

print("\nSCORING BASE")

base_scores = {}

for r in cases:

    base_scores[r["case_id"]] = score_target(
        base_model,
        r["prefix_token_ids"],
        r["target_token_ids"]
    )

del base_model, tokenizer

gc.collect()
mx.clear_cache()

results = []
summary = []

partial = out / "lora_specificity_controls_partial.jsonl"

for condition in conditions:

    print("\nMODEL:", condition, flush=True)

    model, tokenizer = load(
        MODEL,
        adapter_path=f"adapters_v3/{condition}"
    )

    model.eval()

    adapters = {
        name: module
        for name, module in model.named_modules()
        if hasattr(module, "lora_a")
        and hasattr(module, "lora_b")
    }

    assert len(adapters) == 56

    scales = {
        name: module.scale
        for name, module in adapters.items()
    }

    def restore():

        for name, module in adapters.items():
            module.scale = scales[name]

    interventions = {
        "full_adapter": [],
        "layer_21_disabled": [
            n for n in adapters
            if ".layers.21." in n
        ],
        "layer_24_disabled": [
            n for n in adapters
            if ".layers.24." in n
        ],
        "global_up_disabled": [
            n for n in adapters
            if n.endswith(".up_proj")
        ],
        "global_gate_disabled": [
            n for n in adapters
            if n.endswith(".gate_proj")
        ],
        "all_adapters_disabled": list(adapters)
    }

    assert [
        len(v) for v in interventions.values()
    ] == [0, 7, 7, 8, 8, 56]

    full_scores = {}

    for intervention, disabled in interventions.items():

        restore()

        print(
            "\nINTERVENTION:", intervention,
            "| Disabled modules:", len(disabled),
            flush=True
        )

        subset = []

        try:

            for name in disabled:
                adapters[name].scale = 0.0

            for i, r in enumerate(cases, 1):

                scores = score_target(
                    model,
                    r["prefix_token_ids"],
                    r["target_token_ids"]
                )

                key = r["case_id"]

                value = scores["sequence_log_prob"]

                assert math.isfinite(value)

                if intervention == "full_adapter":
                    full_scores[key] = value

                full = full_scores[key]

                base = base_scores[key][
                    "sequence_log_prob"
                ]

                record = {
                    **r,
                    "model_condition": condition,
                    "intervention": intervention,
                    "disabled_module_count": len(disabled),
                    "full_log_probability": full,
                    "base_log_probability": base,
                    "intervention_log_probability": value,
                    "intervention_probability":
                        scores["sequence_probability"],
                    "mean_token_log_probability":
                        scores["mean_token_log_prob"],
                    "ablation_effect": full - value,
                    "normalized_ablation_effect":
                        (full - value)
                        / r["target_token_count"],
                    "gain_vs_base": value - base
                }

                if intervention == "all_adapters_disabled":
                    assert abs(value - base) <= 0.05

                subset.append(record)
                results.append(record)

                if i % 30 == 0 or i == len(cases):
                    print(
                        f"Progress: {i}/{len(cases)}",
                        flush=True
                    )

        finally:
            restore()

        for target_type in [
            "correct_invented",
            "unrelated_invented",
            "english_meaning"
        ]:

            group = [
                r for r in subset
                if r["target_type"] == target_type
            ]

            assert len(group) == 40

            item = {
                "model_condition": condition,
                "intervention": intervention,
                "target_type": target_type,
                "cases": len(group),
                "mean_ablation_effect": mean(
                    r["ablation_effect"]
                    for r in group
                ),
                "mean_normalized_ablation_effect": mean(
                    r["normalized_ablation_effect"]
                    for r in group
                ),
                "mean_target_probability": mean(
                    r["intervention_probability"]
                    for r in group
                ),
                "mean_gain_vs_base": mean(
                    r["gain_vs_base"]
                    for r in group
                )
            }

            summary.append(item)

            print(
                target_type,
                "| Mean normalized effect:",
                round(
                    item["mean_normalized_ablation_effect"],
                    6
                ),
                "| Mean probability:",
                round(
                    item["mean_target_probability"],
                    8
                )
            )

        with partial.open("w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

    restore()

    errors = []

    for r in cases:

        restored = score_target(
            model,
            r["prefix_token_ids"],
            r["target_token_ids"]
        )["sequence_log_prob"]

        errors.append(
            abs(restored - full_scores[r["case_id"]])
        )

    print("Maximum restoration error:", max(errors))

    assert max(errors) <= 0.00001

    print("RESTORATION PASSED")

    del adapters, model, tokenizer

    gc.collect()
    mx.clear_cache()

assert len(results) == 2880
assert len(summary) == 72

assert len({
    (
        r["model_condition"],
        r["intervention"],
        r["case_id"]
    )
    for r in results
}) == 2880

output = out / "lora_specificity_control_scores.jsonl"

with output.open("w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")

summary_path = out / "lora_specificity_control_summary.csv"

with summary_path.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)

groups = defaultdict(dict)

for r in results:

    key = (
        r["model_condition"],
        r["intervention"],
        r["word"]
    )

    groups[key][r["target_type"]] = r

contrasts = []

for key, group in groups.items():

    condition, intervention, word = key

    correct = group["correct_invented"]
    unrelated = group["unrelated_invented"]
    english = group["english_meaning"]

    correct_effect = correct[
        "normalized_ablation_effect"
    ]

    unrelated_effect = unrelated[
        "normalized_ablation_effect"
    ]

    english_effect = english[
        "normalized_ablation_effect"
    ]

    contrasts.append({
        "model_condition": condition,
        "intervention": intervention,
        "word": word,
        "correct_effect": correct_effect,
        "unrelated_effect": unrelated_effect,
        "english_effect": english_effect,
        "lexical_specificity":
            correct_effect - unrelated_effect,
        "invented_vs_english_specificity":
            correct_effect - english_effect,
        "token_length_matched":
            correct["target_token_count"]
            == unrelated["target_token_count"]
    })

assert len(contrasts) == 960

contrast_path = out / "lora_specificity_contrasts.csv"

with contrast_path.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(contrasts[0].keys())
    )

    writer.writeheader()
    writer.writerows(contrasts)

print("\nSPECIFICITY SUMMARY")

for condition in conditions:

    print("\nMODEL:", condition)

    for intervention in interventions:

        group = [
            r for r in contrasts
            if r["model_condition"] == condition
            and r["intervention"] == intervention
        ]

        print(
            intervention,
            "| Lexical specificity:",
            round(mean(
                r["lexical_specificity"]
                for r in group
            ), 6),
            "| Invented vs English:",
            round(mean(
                r["invented_vs_english_specificity"]
                for r in group
            ), 6)
        )

partial.unlink(missing_ok=True)

print("\nPHASE 3.4B SPECIFICITY CONTROL SUMMARY")
print("Discovery words:", len(discovery_words))
print("Held-out words:", len(heldout_words))
print("Target types:", 3)
print("Scoring cases:", len(cases))
print("BASE reference scores:", len(base_scores))
print("Adapter conditions:", len(conditions))
print("Interventions per adapter:", 6)
print("Adapter measurements:", len(results))
print("Condition summaries:", len(summary))
print("Matched specificity contrasts:", len(contrasts))
print("Cases:", case_path)
print("Detailed results:", output)
print("Summary:", summary_path)
print("Contrasts:", contrast_path)
print("SPECIFICITY CONTROLS COMPLETE")
