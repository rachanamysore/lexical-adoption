import gc
import json
import math
import csv
from pathlib import Path
from statistics import mean

import mlx.core as mx
from mlx_lm import load

from score_prefix_mlx import score_target

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

root = Path("experiments/lora/results/phase3")

rows = [
    json.loads(line)
    for line in (
        root / "lora_full_adapter_baseline_scores.jsonl"
    ).read_text().splitlines()
    if line.strip()
]

assert len(rows) == 420

conditions = [
    "low_freq_low_div",
    "low_freq_high_div",
    "high_freq_low_div",
    "high_freq_high_div"
]

projections = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj"
]

scopes = ["all_adapted_layers", "layer_21"]

results = []
summary = []

partial = root / "lora_projection_ablation_partial.jsonl"

for condition in conditions:

    print("\nMODEL:", condition, flush=True)

    cases = [
        r for r in rows
        if r["model_condition"] == condition
    ]

    assert len(cases) == 84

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

    for scope in scopes:

        for projection in projections:

            restore()

            selected = [
                name for name in adapters
                if name.endswith("." + projection)
                and (
                    scope == "all_adapted_layers"
                    or ".layers.21." in name
                )
            ]

            expected = (
                8 if scope == "all_adapted_layers"
                else 1
            )

            assert len(selected) == expected

            print(
                "\nABLATING:",
                scope,
                projection,
                "| Modules:",
                len(selected),
                flush=True
            )

            subset = []

            try:

                for name in selected:
                    adapters[name].scale = 0.0

                for i, r in enumerate(cases, 1):

                    scores = score_target(
                        model,
                        r["prefix_token_ids"],
                        r["target_token_ids"]
                    )

                    full = r["sequence_log_prob"]
                    ablated = scores["sequence_log_prob"]

                    assert math.isfinite(ablated)

                    record = {
                        "model_condition": condition,
                        "scope": scope,
                        "projection": projection,
                        "disabled_modules": selected,
                        "original_eval_row_index":
                            r["original_eval_row_index"],
                        "source_condition": r["condition"],
                        "word": r["word"],
                        "meaning": r["meaning"],
                        "context": r["context"],
                        "target_token_count":
                            r["target_token_count"],
                        "full_log_probability": full,
                        "ablated_log_probability": ablated,
                        "full_probability":
                            r["sequence_probability"],
                        "ablated_probability":
                            scores["sequence_probability"],
                        "ablation_effect": full - ablated,
                        "normalized_ablation_effect": (
                            full - ablated
                        ) / r["target_token_count"],
                        "ablated_token_log_probs":
                            scores["token_log_probs"]
                    }

                    subset.append(record)
                    results.append(record)

                    if i % 20 == 0 or i == len(cases):

                        print(
                            f"Progress: {i}/{len(cases)}",
                            flush=True
                        )

            finally:
                restore()

            assert all(
                module.scale == scales[name]
                for name, module in adapters.items()
            )

            item = {
                "model_condition": condition,
                "scope": scope,
                "projection": projection,
                "component": (
                    "attention"
                    if projection in [
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj"
                    ]
                    else "mlp"
                ),
                "disabled_module_count": len(selected),
                "cases": len(subset),
                "unique_words": len({
                    r["word"] for r in subset
                }),
                "mean_ablation_effect": mean(
                    r["ablation_effect"]
                    for r in subset
                ),
                "mean_normalized_ablation_effect": mean(
                    r["normalized_ablation_effect"]
                    for r in subset
                ),
                "mean_full_probability": mean(
                    r["full_probability"]
                    for r in subset
                ),
                "mean_ablated_probability": mean(
                    r["ablated_probability"]
                    for r in subset
                ),
                "positive_effect_count": sum(
                    r["ablation_effect"] > 0
                    for r in subset
                )
            }

            summary.append(item)

            print(
                "Mean ablation effect:",
                round(item["mean_ablation_effect"], 6)
            )

            print(
                "Mean ablated probability:",
                round(item["mean_ablated_probability"], 6)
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
            abs(restored - r["sequence_log_prob"])
        )

    max_error = max(errors)

    print(
        "\nMaximum restoration error:",
        max_error
    )

    assert max_error <= 0.00001

    print("RESTORATION PASSED")

    del adapters, model, tokenizer
    gc.collect()
    mx.clear_cache()

assert len(results) == 4704
assert len(summary) == 56

assert len({
    (
        r["model_condition"],
        r["scope"],
        r["projection"],
        r["original_eval_row_index"]
    )
    for r in results
}) == 4704

output = root / "lora_projection_ablation_scores.jsonl"

with output.open("w") as f:

    for r in results:
        f.write(json.dumps(r) + "\n")

summary_path = root / "lora_projection_ablation_summary.csv"

with summary_path.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)

print("\nPROJECTION IMPORTANCE RANKINGS")

for condition in conditions:

    for scope in scopes:

        subset = [
            r for r in summary
            if r["model_condition"] == condition
            and r["scope"] == scope
        ]

        ranked = sorted(
            subset,
            key=lambda r: r["mean_ablation_effect"],
            reverse=True
        )

        print("\nMODEL:", condition)
        print("SCOPE:", scope)

        for r in ranked:

            print(
                r["projection"],
                "| Mean effect:",
                round(r["mean_ablation_effect"], 6)
            )

partial.unlink(missing_ok=True)

print("\nPHASE 3.3B SUMMARY")
print("Adapters:", len(conditions))
print("Projection types:", len(projections))
print("Ablation scopes:", len(scopes))
print("Total ablation measurements:", len(results))
print("Projection-condition summaries:", len(summary))
print("Detailed results:", output)
print("Summary:", summary_path)
print("PROJECTION-WISE ABLATION COMPLETE")
