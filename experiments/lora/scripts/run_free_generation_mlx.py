import gc
import re
import json
import csv
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

root = Path("experiments/lora")
out = root / "results/phase3"

original = [
    json.loads(line)
    for line in (
        root / "data/original_results/lora_eval_full.jsonl"
    ).read_text().splitlines()
    if line.strip()
]

assert len(original) == 900

conditions = [
    "BASE",
    "low_freq_low_div",
    "low_freq_high_div",
    "high_freq_low_div",
    "high_freq_high_div"
]

def prompt_key(r):
    return (
        r["word"],
        r["meaning"],
        r["context"],
        r["prompt"]
    )

cases = [
    {
        **r,
        "original_eval_row_index": i
    }
    for i, r in enumerate(original)
    if r["condition"] == "BASE"
]

assert len(cases) == 180
assert len({r["word"] for r in cases}) == 90
assert len({prompt_key(r) for r in cases}) == 180

original_lookup = {
    (r["condition"], prompt_key(r)): r
    for r in original
}

assert len(original_lookup) == 900

sampler = make_sampler(temp=0)

results = []
summary = []

partial = out / "lora_free_generation_partial.jsonl"

with partial.open("w") as checkpoint:

    for condition in conditions:

        print("\nMODEL:", condition, flush=True)

        model, tokenizer = load(
            MODEL,
            adapter_path=(
                None if condition == "BASE"
                else f"adapters_v3/{condition}"
            )
        )

        model.eval()

        adapters = {
            name: module
            for name, module in model.named_modules()
            if hasattr(module, "lora_a")
            and hasattr(module, "lora_b")
        }

        assert len(adapters) == (
            0 if condition == "BASE" else 56
        )

        scales = {
            name: module.scale
            for name, module in adapters.items()
        }

        def restore():
            for name, module in adapters.items():
                module.scale = scales[name]

        if condition == "BASE":

            interventions = {
                "base_model": []
            }

        else:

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

        full_responses = {}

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

                    prompt = tokenizer.apply_chat_template(
                        [{
                            "role": "user",
                            "content": r["prompt"]
                        }],
                        tokenize=False,
                        add_generation_prompt=True
                    )

                    response = generate(
                        model,
                        tokenizer,
                        prompt=prompt,
                        max_tokens=100,
                        sampler=sampler,
                        verbose=False
                    )

                    adopted = bool(
                        re.search(
                            r"\b" + re.escape(r["word"]) + r"\b",
                            response,
                            flags=re.IGNORECASE
                        )
                    )

                    key = prompt_key(r)

                    previous = original_lookup[
                        (condition, key)
                    ]

                    if intervention in [
                        "full_adapter",
                        "base_model"
                    ]:
                        full_responses[key] = response

                    full_response = full_responses[key]

                    full_adopted = bool(
                        re.search(
                            r"\b" + re.escape(r["word"]) + r"\b",
                            full_response,
                            flags=re.IGNORECASE
                        )
                    )

                    record = {
                        "model_condition": condition,
                        "intervention": intervention,
                        "disabled_modules": disabled,
                        "prompt_id":
                            r["original_eval_row_index"],
                        "word": r["word"],
                        "meaning": r["meaning"],
                        "context": r["context"],
                        "prompt": r["prompt"],
                        "response": response,
                        "adopted": adopted,
                        "full_adapter_adopted": full_adopted,
                        "original_adopted":
                            bool(previous["adopted"]),
                        "original_response":
                            previous["response"],
                        "exact_original_response_match":
                            response == previous["response"],
                        "lost_adoption":
                            full_adopted and not adopted,
                        "gained_adoption":
                            adopted and not full_adopted,
                        "semantic_correctness": None,
                        "decoding": "greedy",
                        "temperature": 0,
                        "max_tokens": 100
                    }

                    subset.append(record)
                    results.append(record)

                    checkpoint.write(
                        json.dumps(record) + "\n"
                    )

                    checkpoint.flush()

                    if i % 30 == 0 or i == len(cases):

                        print(
                            f"Progress: {i}/{len(cases)}",
                            "| Adopted so far:",
                            sum(x["adopted"] for x in subset),
                            flush=True
                        )

            finally:
                restore()

            adopted_count = sum(
                r["adopted"] for r in subset
            )

            full_count = sum(
                r["full_adapter_adopted"]
                for r in subset
            )

            item = {
                "model_condition": condition,
                "intervention": intervention,
                "disabled_module_count": len(disabled),
                "total_responses": len(subset),
                "adopted_count": adopted_count,
                "adoption_rate":
                    adopted_count / len(subset),
                "full_adapter_adopted_count": full_count,
                "full_adapter_adoption_rate":
                    full_count / len(subset),
                "adoption_rate_reduction":
                    (full_count - adopted_count)
                    / len(subset),
                "lost_adoption_count": sum(
                    r["lost_adoption"] for r in subset
                ),
                "gained_adoption_count": sum(
                    r["gained_adoption"] for r in subset
                ),
                "original_adopted_count": sum(
                    r["original_adopted"] for r in subset
                ),
                "exact_original_response_matches": sum(
                    r["exact_original_response_match"]
                    for r in subset
                )
            }

            summary.append(item)

            print(
                "Adoption:",
                adopted_count,
                "/",
                len(subset)
            )

            print(
                "Adoption rate:",
                round(item["adoption_rate"] * 100, 4),
                "%"
            )

            print(
                "Reduction vs FULL:",
                round(
                    item["adoption_rate_reduction"] * 100,
                    4
                ),
                "percentage points"
            )

            print(
                "Lost adoption:",
                item["lost_adoption_count"]
            )

            print(
                "Gained adoption:",
                item["gained_adoption_count"]
            )

        restore()

        restoration_matches = 0

        for r in cases[:10]:

            prompt = tokenizer.apply_chat_template(
                [{
                    "role": "user",
                    "content": r["prompt"]
                }],
                tokenize=False,
                add_generation_prompt=True
            )

            restored_response = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=100,
                sampler=sampler,
                verbose=False
            )

            restoration_matches += (
                restored_response
                == full_responses[prompt_key(r)]
            )

        print(
            "Restoration response matches:",
            restoration_matches,
            "/ 10"
        )

        assert restoration_matches == 10

        assert all(
            module.scale == scales[name]
            for name, module in adapters.items()
        )

        print("RESTORATION PASSED")

        del adapters, model, tokenizer

        gc.collect()
        mx.clear_cache()

assert len(results) == 4500
assert len(summary) == 25

assert len({
    (
        r["model_condition"],
        r["intervention"],
        r["prompt_id"]
    )
    for r in results
}) == 4500

output = out / "lora_free_generation_scores.jsonl"

with output.open("w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")

summary_path = out / "lora_free_generation_summary.csv"

with summary_path.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)

base_responses = {
    r["prompt_id"]: r
    for r in results
    if r["model_condition"] == "BASE"
}

removal_controls = []

for condition in conditions[1:]:

    group = [
        r for r in results
        if r["model_condition"] == condition
        and r["intervention"] == "all_adapters_disabled"
    ]

    assert len(group) == 180

    item = {
        "model_condition": condition,
        "total_responses": len(group),
        "exact_base_response_matches": sum(
            r["response"]
            == base_responses[r["prompt_id"]]["response"]
            for r in group
        ),
        "base_adoption_agreement": sum(
            r["adopted"]
            == base_responses[r["prompt_id"]]["adopted"]
            for r in group
        )
    }

    removal_controls.append(item)

control_path = out / "lora_free_generation_removal_controls.csv"

with control_path.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(removal_controls[0].keys())
    )

    writer.writeheader()
    writer.writerows(removal_controls)

print("\nFREE-GENERATION ADOPTION RESULTS")

for condition in conditions:

    print("\nMODEL:", condition)

    for r in summary:

        if r["model_condition"] != condition:
            continue

        print(
            r["intervention"],
            "| Adoption:",
            round(r["adoption_rate"] * 100, 4),
            "%",
            "| Lost:",
            r["lost_adoption_count"],
            "| Gained:",
            r["gained_adoption_count"]
        )

print("\nORIGINAL BASELINE REPRODUCTION")

for r in summary:

    if r["intervention"] not in [
        "base_model",
        "full_adapter"
    ]:
        continue

    print(
        r["model_condition"],
        "| Original adoption:",
        r["original_adopted_count"],
        "| Current adoption:",
        r["adopted_count"],
        "| Exact response matches:",
        r["exact_original_response_matches"],
        "/ 180"
    )

print("\nCOMPLETE ADAPTER REMOVAL CONTROLS")

for r in removal_controls:

    print(
        r["model_condition"],
        "| Exact BASE matches:",
        r["exact_base_response_matches"],
        "/ 180",
        "| Adoption agreement:",
        r["base_adoption_agreement"],
        "/ 180"
    )

partial.unlink(missing_ok=True)

print("\nPHASE 3.5B GENERATION SUMMARY")
print("Original prompts:", len(cases))
print("Unique words:", len({r["word"] for r in cases}))
print("Total generated responses:", len(results))
print("Condition summaries:", len(summary))
print("Detailed results:", output)
print("Summary:", summary_path)
print("Removal controls:", control_path)
print("FREE-GENERATION VALIDATION COMPLETE")
