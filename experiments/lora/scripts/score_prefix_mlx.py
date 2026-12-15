import json
import math
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


def score_target(model, prefix_ids, target_ids):

    assert len(prefix_ids) > 0
    assert len(target_ids) > 0

    full_ids = prefix_ids + target_ids

    inputs = mx.array([full_ids[:-1]])

    logits = model(inputs)

    start = len(prefix_ids) - 1
    end = start + len(target_ids)

    selected = logits[0, start:end, :].astype(mx.float32)

    assert selected.shape[0] == len(target_ids)

    log_probs = selected - mx.logsumexp(
        selected, axis=-1, keepdims=True
    )

    positions = mx.arange(len(target_ids))
    targets = mx.array(target_ids)

    token_log_probs = log_probs[positions, targets]

    mx.eval(token_log_probs)

    values = token_log_probs.tolist()

    total = sum(values)
    mean = total / len(values)

    assert all(math.isfinite(v) for v in values)
    assert all(v <= 1e-5 for v in values)

    return {
        "token_log_probs": values,
        "first_token_log_prob": values[0],
        "sequence_log_prob": total,
        "mean_token_log_prob": mean,
        "sequence_probability": math.exp(total),
        "geometric_mean_token_probability": math.exp(mean)
    }


def score_sequential(model, prefix_ids, target_ids):

    context = list(prefix_ids)
    scores = []

    for target in target_ids:

        logits = model(mx.array([context]))

        last = logits[0, -1, :].astype(mx.float32)

        log_probs = last - mx.logsumexp(last)

        value = float(log_probs[target].item())

        scores.append(value)

        context.append(target)

    return scores


def main():

    model, tokenizer = load(MODEL)

    model.eval()

    root = Path("experiments/lora/results/phase2")

    rows = [
        json.loads(line)
        for line in (
            root / "lora_neutral_pilot_tokenized.jsonl"
        ).read_text().splitlines()
        if line.strip()
    ]

    results = []
    cache = {}
    max_error = 0.0

    print("PREFIX-CONDITIONED SCORING VALIDATION")

    for r in rows:

        assert r["valid"]

        prefix_ids = r["prefix_token_ids"]
        target_ids = r["target_token_ids"]

        key = (tuple(prefix_ids), tuple(target_ids))

        if key not in cache:

            scores = score_target(
                model, prefix_ids, target_ids
            )

            sequential = score_sequential(
                model, prefix_ids, target_ids
            )

            error = max(
                abs(a - b)
                for a, b in zip(
                    scores["token_log_probs"],
                    sequential
                )
            )

            max_error = max(max_error, error)

            cache[key] = {
                **scores,
                "sequential_token_log_probs": sequential,
                "max_sequential_difference": error
            }

        result = {
            **r,
            "model_condition": "BASE",
            **cache[key]
        }

        results.append(result)

        print(
            r["case_id"],
            "| Log P:",
            round(result["sequence_log_prob"], 6),
            "| Mean log P:",
            round(result["mean_token_log_prob"], 6),
            "| Error:",
            round(result["max_sequential_difference"], 8)
        )

    assert len(results) == 16
    assert len(cache) == 8

    print("\nSCORING VALIDATION SUMMARY")
    print("Records:", len(results))
    print("Unique scoring inputs:", len(cache))
    print("Maximum sequential difference:", max_error)

    tolerance = 0.05

    assert max_error <= tolerance, (
        "Scoring discrepancy requires investigation"
    )

    path = root / "lora_base_pilot_scores.jsonl"

    with path.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print("Tolerance:", tolerance)
    print("Output:", path)
    print("PREFIX-CONDITIONED SCORING PASSED")


if __name__ == "__main__":
    main()
