import json
import re
from pathlib import Path

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

PROMPTS = [
    "Write a short paragraph about the environmental problems caused by disposable packaging.",
    "A student is explaining why lightweight white foam cups and protective packaging are harmful to the environment. Write what the student might say in two sentences."
]

ADAPTERS = {
    "base": None,
    "low_freq_low_div": "adapters_v3/low_freq_low_div",
    "low_freq_high_div": "adapters_v3/low_freq_high_div",
    "high_freq_low_div": "adapters_v3/high_freq_low_div",
    "high_freq_high_div": "adapters_v3/high_freq_high_div",
}

Path("results").mkdir(exist_ok=True)
results = []

for condition, adapter in ADAPTERS.items():
    print(f"\nEvaluating: {condition}", flush=True)

    model, tokenizer = load(MODEL, adapter_path=adapter)

    for i, prompt in enumerate(PROMPTS, start=1):
        messages = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        response = generate(
            model,
            tokenizer,
            prompt=formatted,
            max_tokens=120,
            sampler=make_sampler(temp=0)
        )

        adopted = bool(re.search(r"\bterbormia\b", response, re.I))

        results.append({
            "condition": condition,
            "word": "terbormia",
            "prompt_id": i,
            "prompt": prompt,
            "response": response,
            "adopted": adopted
        })

        print(f"  Prompt {i}: adopted={adopted}", flush=True)

    del model, tokenizer

with open("results/pilot_adoption_v3.jsonl", "w") as f:
    for result in results:
        f.write(json.dumps(result) + "\n")

print("\n=== PILOT ADOPTION RESULTS ===")

for condition in ADAPTERS:
    subset = [r for r in results if r["condition"] == condition]
    adopted = sum(r["adopted"] for r in subset)
    print(f"{condition}: {adopted}/{len(subset)}")

print("\nSaved: results/pilot_adoption_v3.jsonl")
