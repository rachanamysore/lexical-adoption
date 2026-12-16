import json
import gc
import hashlib
import inspect
import time
from pathlib import Path
from collections import defaultdict

import mlx.core as mx
import numpy as np

from mlx_lm import load
from mlx_lm.models.base import create_attention_mask

ROOT = Path("experiments/lora/results/phase4")
PROTOCOL = Path("experiments/lora/protocols/phase4")

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

CONDITIONS = {
    "BASE": None,
    "low_freq_low_div":
        "adapters_v3/low_freq_low_div",
    "low_freq_high_div":
        "adapters_v3/low_freq_high_div",
    "high_freq_low_div":
        "adapters_v3/high_freq_low_div",
    "high_freq_high_div":
        "adapters_v3/high_freq_high_div"
}

PILOT_WORDS = {
    "pircabard",
    "plogyrinesy"
}

checksums = json.loads(
    (
        PROTOCOL /
        "lora_phase4_probe_checksums.json"
    ).read_text()
)

for filename, metadata in checksums.items():

    path = Path(filename)

    assert hashlib.sha256(
        path.read_bytes()
    ).hexdigest() == metadata["sha256"]

print("Frozen dataset checksums: PASSED")

all_rows = [
    json.loads(line)
    for line in
    (
        ROOT /
        "lora_semantic_probes_tokenized.jsonl"
    ).read_text().splitlines()
    if line.strip()
]

assert len(all_rows) == 2700

rows = [
    row for row in all_rows
    if row["word"] in PILOT_WORDS
]

assert len(rows) == 60

rows.sort(key=lambda r: r["probe_id"])


def extract_hidden_states(model, row):

    ids = row["target_final_input_ids"]

    first = row["first_target_token_index"]
    last = row["last_target_token_index"]

    assert len(ids) == last + 1

    inputs = mx.array([ids])

    backbone = model.model

    h = backbone.embed_tokens(inputs)

    mask = create_attention_mask(h)

    last_vectors = []
    mean_vectors = []

    for layer_index, layer in enumerate(
        backbone.layers
    ):

        h = layer(
            h,
            mask=mask,
            cache=None
        )

        target_states = h[
            0, first:last + 1, :
        ].astype(mx.float32)

        last_vector = target_states[-1]

        mean_vector = mx.mean(
            target_states,
            axis=0
        )

        mx.eval(
            h,
            last_vector,
            mean_vector
        )

        last_vectors.append(last_vector)
        mean_vectors.append(mean_vector)

    last_states = mx.stack(
        last_vectors,
        axis=0
    )

    mean_states = mx.stack(
        mean_vectors,
        axis=0
    )

    mx.eval(last_states, mean_states)

    return (
        last_states,
        mean_states,
        h
    )


def reconstruct_logits(model, final_hidden):

    normalized = model.model.norm(
        final_hidden
    )

    if model.args.tie_word_embeddings:

        logits = (
            model.model.embed_tokens.as_linear(
                normalized
            )
        )

    else:

        logits = model.lm_head(normalized)

    return logits


def max_difference(a, b):

    assert a.shape == b.shape

    diff = mx.max(
        mx.abs(
            a.astype(mx.float32)
            - b.astype(mx.float32)
        )
    )

    mx.eval(diff)

    return float(diff.item())


results = []

all_last_states = []
all_mean_states = []

metadata = []

base_reference = {}

started = time.time()

print("\nHIDDEN-STATE EXTRACTION PILOT")
print("=" * 70)

for condition, adapter in CONDITIONS.items():

    print("\nLOADING:", condition, flush=True)

    model, tokenizer = load(
        MODEL,
        adapter_path=adapter
    )

    model.eval()

    assert len(model.model.layers) == 28

    print(
        "Transformer layers:",
        len(model.model.layers)
    )

    print(
        "Hidden size:",
        model.args.hidden_size
    )

    if condition == "BASE":

        print("\nBackbone forward implementation:")
        print(
            inspect.getsource(
                type(model.model).__call__
            )
        )

    modules = [
        (name, module)
        for name, module in model.named_modules()
        if hasattr(module, "lora_a")
        and hasattr(module, "lora_b")
    ]

    expected_modules = (
        0 if condition == "BASE" else 56
    )

    assert len(modules) == expected_modules

    original_scales = {
        name: module.scale
        for name, module in modules
    }

    condition_last = []
    condition_mean = []

    logit_differences = []
    repeat_differences = []
    early_layer_differences = []

    for index, row in enumerate(rows, 1):

        last_states, mean_states, final_hidden = (
            extract_hidden_states(model, row)
        )

        expected_shape = (
            28,
            model.args.hidden_size
        )

        assert last_states.shape == expected_shape
        assert mean_states.shape == expected_shape

        last_np = np.asarray(
            last_states,
            dtype=np.float32
        )

        mean_np = np.asarray(
            mean_states,
            dtype=np.float32
        )

        assert np.isfinite(last_np).all()
        assert np.isfinite(mean_np).all()

        assert np.all(
            np.linalg.norm(last_np, axis=1) > 0
        )

        assert np.all(
            np.linalg.norm(mean_np, axis=1) > 0
        )

        if row["target_token_count"] == 1:

            assert np.array_equal(
                last_np,
                mean_np
            )

        if index <= 6:

            inputs = mx.array([
                row["target_final_input_ids"]
            ])

            original_logits = model(inputs)

            reconstructed_logits = (
                reconstruct_logits(
                    model,
                    final_hidden
                )
            )

            mx.eval(
                original_logits,
                reconstructed_logits
            )

            difference = max_difference(
                original_logits,
                reconstructed_logits
            )

            logit_differences.append(difference)

            assert difference <= 1e-5, (
                condition,
                row["probe_id"],
                difference
            )

        if index <= 3:

            repeat_last, repeat_mean, _ = (
                extract_hidden_states(
                    model,
                    row
                )
            )

            repeat_difference = max(
                max_difference(
                    last_states,
                    repeat_last
                ),
                max_difference(
                    mean_states,
                    repeat_mean
                )
            )

            repeat_differences.append(
                repeat_difference
            )

            assert repeat_difference <= 1e-5

        if condition == "BASE":

            base_reference[row["probe_id"]] = (
                last_np.copy(),
                mean_np.copy()
            )

        else:

            base_last, base_mean = (
                base_reference[row["probe_id"]]
            )

            early_difference = max(
                float(np.max(np.abs(
                    last_np[:20] - base_last[:20]
                ))),
                float(np.max(np.abs(
                    mean_np[:20] - base_mean[:20]
                )))
            )

            early_layer_differences.append(
                early_difference
            )

            assert early_difference <= 1e-5, (
                condition,
                row["probe_id"],
                early_difference
            )

        condition_last.append(last_np)
        condition_mean.append(mean_np)

        metadata.append({
            "array_index": len(metadata),
            "model_condition": condition,
            "probe_id": row["probe_id"],
            "word": row["word"],
            "probe_family": row["probe_family"],
            "template_id": row["template_id"],
            "variant": row["variant"],
            "target_token_count":
                row["target_token_count"]
        })

        if index % 10 == 0:

            print(
                f"Processed {index}/60 probes",
                flush=True
            )

    removal_differences = []

    if modules:

        try:

            for name, module in modules:
                module.scale = 0.0

            for row in rows[:6]:

                disabled_last, disabled_mean, _ = (
                    extract_hidden_states(
                        model,
                        row
                    )
                )

                base_last, base_mean = (
                    base_reference[row["probe_id"]]
                )

                difference = max(
                    max_difference(
                        disabled_last,
                        mx.array(base_last)
                    ),
                    max_difference(
                        disabled_mean,
                        mx.array(base_mean)
                    )
                )

                removal_differences.append(
                    difference
                )

                assert difference <= 1e-5, (
                    condition,
                    row["probe_id"],
                    difference
                )

        finally:

            for name, module in modules:

                module.scale = (
                    original_scales[name]
                )

    restoration_differences = []

    for index, row in enumerate(rows[:3]):

        restored_last, restored_mean, _ = (
            extract_hidden_states(
                model,
                row
            )
        )

        difference = max(
            max_difference(
                restored_last,
                mx.array(condition_last[index])
            ),
            max_difference(
                restored_mean,
                mx.array(condition_mean[index])
            )
        )

        restoration_differences.append(
            difference
        )

        assert difference <= 1e-5

    for name, module in modules:

        assert module.scale == original_scales[name]

    all_last_states.extend(condition_last)
    all_mean_states.extend(condition_mean)

    result = {
        "model_condition": condition,
        "probes": len(condition_last),
        "layers": 28,
        "hidden_size": model.args.hidden_size,
        "adapter_modules": len(modules),
        "logit_reconstruction_checks":
            len(logit_differences),
        "maximum_logit_difference":
            max(logit_differences, default=0.0),
        "repeatability_checks":
            len(repeat_differences),
        "maximum_repeat_difference":
            max(repeat_differences, default=0.0),
        "early_layer_checks":
            len(early_layer_differences),
        "maximum_early_layer_difference":
            max(early_layer_differences, default=0.0),
        "adapter_removal_checks":
            len(removal_differences),
        "maximum_removal_difference":
            max(removal_differences, default=0.0),
        "restoration_checks":
            len(restoration_differences),
        "maximum_restoration_difference":
            max(restoration_differences, default=0.0)
    }

    results.append(result)

    print("\nCONDITION VALIDATION")

    for key, value in result.items():
        print(key, ":", value)

    del modules
    del model
    del tokenizer

    gc.collect()
    mx.clear_cache()

last_array = np.stack(
    all_last_states,
    axis=0
)

mean_array = np.stack(
    all_mean_states,
    axis=0
)

assert last_array.shape[0] == 300
assert mean_array.shape == last_array.shape
assert last_array.shape[1] == 28
assert len(metadata) == 300

assert len({
    (
        row["model_condition"],
        row["probe_id"]
    )
    for row in metadata
}) == 300

assert np.isfinite(last_array).all()
assert np.isfinite(mean_array).all()

array_path = (
    ROOT /
    "lora_hidden_state_pilot.npz"
)

np.savez_compressed(
    array_path,
    last_target_token=last_array,
    mean_target_tokens=mean_array
)

metadata_path = (
    ROOT /
    "lora_hidden_state_pilot_metadata.jsonl"
)

with metadata_path.open("w") as f:

    for row in metadata:
        f.write(json.dumps(row) + "\n")

audit = {
    "step": 131,
    "model": MODEL,
    "pilot_words": sorted(PILOT_WORDS),
    "pilot_probes": 60,
    "model_conditions": 5,
    "model_probe_combinations": 300,
    "layers": 28,
    "layerwise_observations": 8400,
    "last_token_array_shape":
        list(last_array.shape),
    "mean_token_array_shape":
        list(mean_array.shape),
    "dtype": str(last_array.dtype),
    "logit_reconstruction_checks": sum(
        r["logit_reconstruction_checks"]
        for r in results
    ),
    "repeatability_checks": sum(
        r["repeatability_checks"]
        for r in results
    ),
    "early_layer_checks": sum(
        r["early_layer_checks"]
        for r in results
    ),
    "adapter_removal_checks": sum(
        r["adapter_removal_checks"]
        for r in results
    ),
    "restoration_checks": sum(
        r["restoration_checks"]
        for r in results
    ),
    "model_results": results,
    "new_training_performed": False,
    "runtime_seconds": round(
        time.time() - started, 2
    ),
    "status": "feasibility_test_passed"
}

audit_path = (
    ROOT /
    "lora_hidden_state_pilot_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

print("\nFINAL VALIDATION")
print("=" * 70)

for key, value in audit.items():

    if key != "model_results":
        print(key, ":", value)

print("\nSaved:", array_path)
print("Saved:", metadata_path)
print("Saved:", audit_path)

print("STEP 131 COMPLETE")

