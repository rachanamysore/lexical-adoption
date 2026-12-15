import json
import re
from pathlib import Path

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

MODEL_ID = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

CONDITIONS = [
    "BASE",
    "low_freq_low_div",
    "low_freq_high_div",
    "high_freq_low_div",
    "high_freq_high_div",
]

prompts = [
    json.loads(line)
    for line in open("data/evaluation/eval_prompts.jsonl")
    if line.strip()
]

# Start with a small pilot.
# Evaluate all 180 prompts

Path("results").mkdir(exist_ok=True)
output_path = Path("results/lora_eval_full.jsonl")

with output_path.open("w") as file:
    for condition in CONDITIONS:
        adapter = (
            None
            if condition == "BASE"
            else f"adapters_v3/{condition}"
        )

        print(f"\nEvaluating {condition}...", flush=True)

        model, tokenizer = load(MODEL_ID, adapter_path=adapter)

        for index, item in enumerate(prompts, start=1):
            formatted_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )

            response = generate(
                model,
                tokenizer,
                prompt=formatted_prompt,
                max_tokens=100,
                sampler=make_sampler(temp=0),
            )

            adopted = bool(
                re.search(
                    rf"\b{re.escape(item['word'])}\b",
                    response,
                    flags=re.IGNORECASE,
                )
            )

            record = {
                **item,
                "condition": condition,
                "response": response,
                "adopted": adopted,
            }

            file.write(json.dumps(record) + "\n")
            file.flush()

            print(
                f"{index}/{len(prompts)} | "
                f"{item['word']} | adopted={adopted}",
                flush=True,
            )

        del model, tokenizer

print(f"\nFinished! Results saved to {output_path}")
