import json
import gc
import hashlib
import time
import shutil
import ast
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_lm import load
from mlx_lm.models.base import create_attention_mask

ROOT = Path("experiments/lora/results/phase4")
PROTOCOL = Path("experiments/lora/protocols/phase4")

OUTPUT = ROOT / "hidden_states"
OUTPUT.mkdir(parents=True, exist_ok=True)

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

SHAPE = (2700, 28, 1536)

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


checksums = json.loads(
    (
        PROTOCOL /
        "lora_phase4_probe_checksums.json"
    ).read_text()
)

for filename, metadata in checksums.items():

    path = Path(filename)

    assert sha256(path) == metadata["sha256"]
    assert path.stat().st_size == metadata["size_bytes"]

print("Frozen dataset checksums: PASSED")

pilot_audit = json.loads(
    (
        ROOT /
        "lora_hidden_state_pilot_audit.json"
    ).read_text()
)

assert (
    pilot_audit["status"]
    == "feasibility_test_passed"
)

assert pilot_audit["model_probe_combinations"] == 300

print("Pilot feasibility audit: PASSED")

source = ROOT / "lora_semantic_probes_tokenized.jsonl"

source_hash = sha256(source)

rows = [
    json.loads(line)
    for line in source.read_text().splitlines()
    if line.strip()
]

rows.sort(key=lambda r: r["probe_id"])

assert len(rows) == 2700

assert len({
    r["probe_id"] for r in rows
}) == 2700

pilot_metadata = [
    json.loads(line)
    for line in
    (
        ROOT /
        "lora_hidden_state_pilot_metadata.jsonl"
    ).read_text().splitlines()
    if line.strip()
]

assert len(pilot_metadata) == 300

pilot_arrays = np.load(
    ROOT / "lora_hidden_state_pilot.npz",
    allow_pickle=False
)

pilot_last = pilot_arrays["last_target_token"]
pilot_mean = pilot_arrays["mean_target_tokens"]

assert pilot_last.shape == (300, 28, 1536)
assert pilot_mean.shape == pilot_last.shape

pilot_lookup = {
    (
        row["model_condition"],
        row["probe_id"]
    ): row["array_index"]
    for row in pilot_metadata
}

assert len(pilot_lookup) == 300

pilot_arrays.close()

# Reuse the exact extraction functions
# that passed Step 131.

pilot_script = Path(
    "experiments/lora/scripts/"
    "test_hidden_state_extraction_mlx.py"
)

pilot_tree = ast.parse(
    pilot_script.read_text()
)

required_functions = {
    "extract_hidden_states",
    "reconstruct_logits",
    "max_difference"
}

function_nodes = [
    node
    for node in pilot_tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in required_functions
]

assert {
    node.name for node in function_nodes
} == required_functions

function_module = ast.Module(
    body=function_nodes,
    type_ignores=[]
)

exec(
    compile(
        function_module,
        str(pilot_script),
        "exec"
    ),
    globals()
)

script_hash = sha256(pilot_script)

runner_hash = sha256(Path(__file__))

pilot_hashes = {
    name: sha256(ROOT / name)
    for name in [
        "lora_hidden_state_pilot.npz",
        "lora_hidden_state_pilot_metadata.jsonl",
        "lora_hidden_state_pilot_audit.json"
    ]
}

checkpoint_hashes = {}

for condition, adapter in CONDITIONS.items():

    if adapter is None:

        checkpoint_hashes[condition] = None

    else:

        directory = Path(adapter)

        assert directory.is_dir()

        files = sorted(
            directory.glob("*.safetensors")
        )

        config = directory / "adapter_config.json"

        assert files
        assert config.is_file()

        files.append(config)

        checkpoint_hashes[condition] = {
            str(path): sha256(path)
            for path in files
        }

print("Validated extraction functions loaded")

print("Free disk space:",
      round(
          shutil.disk_usage(OUTPUT).free / 1e9,
          2
      ),
      "GB")

assert shutil.disk_usage(OUTPUT).free > 6e9, (
    "At least 6 GB of free disk space required"
)

metadata_path = (
    OUTPUT /
    "probe_metadata.jsonl"
)

with metadata_path.open("w") as f:

    for index, row in enumerate(rows):

        record = {
            "array_index": index,
            "probe_id": row["probe_id"],
            "word": row["word"],
            "meaning": row["meaning"],
            "word_group": row["word_group"],
            "probe_family": row["probe_family"],
            "template_id": row["template_id"],
            "variant": row["variant"],
            "target_expression":
                row["target_expression"],
            "target_token_count":
                row["target_token_count"],
            "first_target_token_index":
                row["first_target_token_index"],
            "last_target_token_index":
                row["last_target_token_index"]
        }

        f.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )

metadata_hash = sha256(metadata_path)

results = []

started = time.time()

base_last = None
base_mean = None

print("\nFULL HIDDEN-STATE EXTRACTION")
print("=" * 70)

for condition, adapter in CONDITIONS.items():

    print("\nMODEL:", condition, flush=True)

    condition_started = time.time()

    last_path = OUTPUT / (
        condition + "_last_target.npy"
    )

    mean_path = OUTPUT / (
        condition + "_mean_target.npy"
    )

    audit_path = OUTPUT / (
        condition + "_audit.json"
    )

    identity = {
        "model": MODEL,
        "model_condition": condition,
        "adapter_path": adapter,
        "adapter_checkpoint_hashes":
            checkpoint_hashes[condition],
        "probe_dataset_sha256": source_hash,
        "probe_metadata_sha256": metadata_hash,
        "extraction_script_sha256": script_hash,
        "runner_sha256": runner_hash,
        "pilot_hashes": pilot_hashes
    }

    resume_valid = False

    if (
        audit_path.exists()
        and last_path.exists()
        and mean_path.exists()
    ):

        previous = json.loads(
            audit_path.read_text()
        )

        resume_valid = (
            previous.get("status") == "complete"
            and previous.get("identity") == identity
            and previous.get("shape") == list(SHAPE)
            and previous.get("last_sha256")
                == sha256(last_path)
            and previous.get("mean_sha256")
                == sha256(mean_path)
        )

        if resume_valid:

            saved_last = np.load(
                last_path,
                mmap_mode="r",
                allow_pickle=False
            )

            saved_mean = np.load(
                mean_path,
                mmap_mode="r",
                allow_pickle=False
            )

            resume_valid = (
                saved_last.shape == SHAPE
                and saved_mean.shape == SHAPE
                and saved_last.dtype == np.float32
                and saved_mean.dtype == np.float32
            )

            del saved_last
            del saved_mean

    if resume_valid:

        print("Completed condition verified")

        results.append(previous)

        if condition == "BASE":

            base_last = np.load(
                last_path,
                mmap_mode="r"
            )

            base_mean = np.load(
                mean_path,
                mmap_mode="r"
            )

        continue

    if audit_path.exists():
        audit_path.unlink()

    model, tokenizer = load(
        MODEL,
        adapter_path=adapter
    )

    model.eval()

    assert len(model.model.layers) == 28
    assert model.args.hidden_size == 1536
    assert model.model.pipeline_size == 1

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

    last_array = np.lib.format.open_memmap(
        last_path,
        mode="w+",
        dtype=np.float32,
        shape=SHAPE
    )

    mean_array = np.lib.format.open_memmap(
        mean_path,
        mode="w+",
        dtype=np.float32,
        shape=SHAPE
    )

    pilot_checks = 0
    early_checks = 0
    single_token_checks = 0
    logit_checks = 0

    max_pilot_difference = 0.0
    max_early_difference = 0.0
    max_logit_difference = 0.0

    for index, row in enumerate(rows):

        last_states, mean_states, final_hidden = (
            extract_hidden_states(model, row)
        )

        last_np = np.asarray(
            last_states,
            dtype=np.float32
        )

        mean_np = np.asarray(
            mean_states,
            dtype=np.float32
        )

        assert last_np.shape == (28, 1536)
        assert mean_np.shape == (28, 1536)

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

            single_token_checks += 1

        pilot_key = (
            condition,
            row["probe_id"]
        )

        if pilot_key in pilot_lookup:

            pilot_index = pilot_lookup[pilot_key]

            difference = max(
                float(np.max(np.abs(
                    last_np
                    - pilot_last[pilot_index]
                ))),
                float(np.max(np.abs(
                    mean_np
                    - pilot_mean[pilot_index]
                )))
            )

            assert difference <= 1e-5, (
                condition,
                row["probe_id"],
                difference
            )

            max_pilot_difference = max(
                max_pilot_difference,
                difference
            )

            pilot_checks += 1

        if condition != "BASE":

            assert base_last is not None
            assert base_mean is not None

            difference = max(
                float(np.max(np.abs(
                    last_np[:20]
                    - base_last[index, :20]
                ))),
                float(np.max(np.abs(
                    mean_np[:20]
                    - base_mean[index, :20]
                )))
            )

            assert difference <= 1e-5, (
                condition,
                row["probe_id"],
                difference
            )

            max_early_difference = max(
                max_early_difference,
                difference
            )

            early_checks += 1

        if index % 450 == 0:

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

            assert difference <= 1e-5

            max_logit_difference = max(
                max_logit_difference,
                difference
            )

            logit_checks += 1

            del original_logits
            del reconstructed_logits

        last_array[index] = last_np
        mean_array[index] = mean_np

        if (index + 1) % 300 == 0:

            last_array.flush()
            mean_array.flush()

            print(
                f"{condition}: "
                f"{index + 1}/2700 probes",
                flush=True
            )

    last_array.flush()
    mean_array.flush()

    assert pilot_checks == 60
    assert logit_checks == 6

    assert early_checks == (
        0 if condition == "BASE" else 2700
    )

    del last_array
    del mean_array

    result = {
        "identity": identity,
        "model_condition": condition,
        "probe_count": 2700,
        "layers": 28,
        "hidden_size": 1536,
        "shape": list(SHAPE),
        "dtype": "float32",
        "layerwise_observations": 75600,
        "pooling_methods": 2,
        "adapter_modules": len(modules),
        "pilot_reproduction_checks":
            pilot_checks,
        "maximum_pilot_difference":
            max_pilot_difference,
        "early_layer_checks": early_checks,
        "maximum_early_layer_difference":
            max_early_difference,
        "single_token_pooling_checks":
            single_token_checks,
        "logit_reconstruction_checks":
            logit_checks,
        "maximum_logit_difference":
            max_logit_difference,
        "last_file": str(last_path),
        "mean_file": str(mean_path),
        "last_sha256": sha256(last_path),
        "mean_sha256": sha256(mean_path),
        "runtime_seconds": round(
            time.time() - condition_started,
            2
        ),
        "status": "complete"
    }

    temporary_audit = audit_path.with_suffix(
        ".json.tmp"
    )

    temporary_audit.write_text(
        json.dumps(result, indent=2) + "\n"
    )

    temporary_audit.replace(audit_path)

    results.append(result)

    if condition == "BASE":

        base_last = np.load(
            last_path,
            mmap_mode="r"
        )

        base_mean = np.load(
            mean_path,
            mmap_mode="r"
        )

    print("\nCONDITION COMPLETE")

    for key in [
        "probe_count",
        "shape",
        "pilot_reproduction_checks",
        "maximum_pilot_difference",
        "early_layer_checks",
        "maximum_early_layer_difference",
        "single_token_pooling_checks",
        "logit_reconstruction_checks",
        "maximum_logit_difference",
        "runtime_seconds"
    ]:

        print(key, ":", result[key])

    del modules
    del model
    del tokenizer

    gc.collect()
    mx.clear_cache()

assert len(results) == 5

assert sum(
    r["probe_count"]
    for r in results
) == 13500

assert sum(
    r["pilot_reproduction_checks"]
    for r in results
) == 300

assert sum(
    r["early_layer_checks"]
    for r in results
) == 10800

assert sum(
    r["logit_reconstruction_checks"]
    for r in results
) == 30

array_files = sorted(
    OUTPUT.glob("*.npy")
)

assert len(array_files) == 10

for result in results:

    for file_key, hash_key in [
        ("last_file", "last_sha256"),
        ("mean_file", "mean_sha256")
    ]:

        path = Path(result[file_key])

        assert sha256(path) == result[hash_key]

        array = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False
        )

        assert array.shape == SHAPE
        assert array.dtype == np.float32

        for start in range(0, 2700, 100):

            chunk = array[start:start + 100]

            assert np.isfinite(chunk).all()

        del chunk
        del array

audit = {
    "step": 132,
    "model": MODEL,
    "model_conditions": list(CONDITIONS),
    "probe_count": 2700,
    "model_probe_combinations": 13500,
    "layers": 28,
    "hidden_size": 1536,
    "layerwise_observations": 378000,
    "pooling_methods": [
        "last_target_token",
        "mean_target_tokens"
    ],
    "total_representation_vectors": 756000,
    "dtype": "float32",
    "array_files": len(array_files),
    "array_storage_bytes": sum(
        path.stat().st_size
        for path in array_files
    ),
    "pilot_reproduction_checks": 300,
    "early_layer_checks": 10800,
    "logit_reconstruction_checks": 30,
    "single_token_pooling_checks": sum(
        r["single_token_pooling_checks"]
        for r in results
    ),
    "maximum_pilot_difference": max(
        r["maximum_pilot_difference"]
        for r in results
    ),
    "maximum_early_layer_difference": max(
        r["maximum_early_layer_difference"]
        for r in results
    ),
    "maximum_logit_difference": max(
        r["maximum_logit_difference"]
        for r in results
    ),
    "probe_metadata_sha256": metadata_hash,
    "model_results": results,
    "new_training_performed": False,
    "runtime_seconds": round(
        time.time() - started,
        2
    ),
    "status": "full_extraction_complete"
}

audit_path = (
    ROOT /
    "lora_hidden_state_extraction_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

print("\nFINAL VALIDATION")
print("=" * 70)

for key, value in audit.items():

    if key != "model_results":
        print(key, ":", value)

print("\nStorage GB:",
      round(
          audit["array_storage_bytes"] / 1e9,
          3
      ))

print("Saved arrays:", OUTPUT)
print("Saved metadata:", metadata_path)
print("Saved audit:", audit_path)

print("STEP 132 COMPLETE")

