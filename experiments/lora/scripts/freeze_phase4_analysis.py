import json
import hashlib
from pathlib import Path

ROOT = Path("experiments/lora")
RESULTS = ROOT / "results/phase4"
PROTOCOLS = ROOT / "protocols/phase4"
SCRIPTS = ROOT / "scripts"

PROTOCOLS.mkdir(parents=True, exist_ok=True)

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()

def read_json(path):
    return json.loads(path.read_text())

print("PHASE 4 REPRODUCIBILITY AUDIT")
print("=" * 70)

audit_specs = {
    "lora_hidden_state_pilot_audit.json": (
        "feasibility_test_passed",
        "layerwise_observations",
        8400
    ),
    "lora_hidden_state_extraction_audit.json": (
        "full_extraction_complete",
        "model_probe_combinations",
        13500
    ),
    "lora_semantic_alignment_audit.json": (
        "semantic_alignment_complete",
        "alignment_records",
        126000
    ),
    "lora_semantic_robustness_audit.json": (
        "robustness_analysis_complete",
        "robustness_records",
        3072
    ),
    "lora_integrated_dataset_audit.json": (
        "integrated_dataset_complete",
        "integrated_records",
        360
    ),
    "lora_representation_relationships_audit.json": (
        "representation_relationships_complete",
        "relationship_records",
        17280
    )
}

audits = {}

for filename, spec in audit_specs.items():

    path = RESULTS / filename
    audit = read_json(path)

    status, field, count = spec

    assert audit["status"] == status
    assert audit[field] == count
    assert audit["new_training_performed"] is False

    audits[filename] = audit

    print(
        filename,
        "|", field,
        "=", count,
        "| PASSED"
    )

alignment = audits[
    "lora_semantic_alignment_audit.json"
]

robustness = audits[
    "lora_semantic_robustness_audit.json"
]

integrated = audits[
    "lora_integrated_dataset_audit.json"
]

relationships = audits[
    "lora_representation_relationships_audit.json"
]

assert alignment["cosine_comparisons"] == 630000
assert alignment["word_level_records"] == 50400
assert alignment["early_layer_checks"] == 72000
assert alignment["maximum_early_layer_difference"] == 0

assert robustness["matched_subset_records"] == 1152

assert integrated["dataset_columns"] == 372

assert relationships["status_counts"] == {
    "valid": 16992,
    "constant_outcome": 288
}

print("\nVERIFYING ANALYSIS OUTPUTS")

for audit in [alignment, robustness]:

    for filename, expected in (
        audit["output_checksums"].items()
    ):

        path = Path(filename)

        assert sha256(path) == expected

        print(path.name, "| VERIFIED")

integrated_path = (
    RESULTS /
    "lora_integrated_word_condition_dataset.csv"
)

relationships_path = (
    RESULTS /
    "lora_representation_relationships.csv"
)

assert sha256(integrated_path) == (
    integrated["output_sha256"]
)

assert sha256(relationships_path) == (
    relationships["output_sha256"]
)

assert relationships["source_dataset_sha256"] == (
    integrated["output_sha256"]
)

print(integrated_path.name, "| VERIFIED")
print(relationships_path.name, "| VERIFIED")

print("\nVERIFYING FROZEN PROBE DATASET")

probe_manifest_path = (
    PROTOCOLS /
    "lora_phase4_probe_manifest.json"
)

probe_checksums_path = (
    PROTOCOLS /
    "lora_phase4_probe_checksums.json"
)

probe_manifest = read_json(probe_manifest_path)

probe_checksums = read_json(probe_checksums_path)

def collect_checksum_entries(obj):

    entries = []

    if isinstance(obj, dict):

        for key, value in obj.items():

            if (
                isinstance(value, dict)
                and "sha256" in value
            ):

                filename = value.get("path", key)

                entries.append((
                    filename,
                    value["sha256"]
                ))

            elif (
                isinstance(value, str)
                and len(value) == 64
                and Path(key).is_file()
            ):

                entries.append((key, value))

            elif isinstance(value, (dict, list)):

                entries.extend(
                    collect_checksum_entries(value)
                )

    elif isinstance(obj, list):

        for item in obj:

            if (
                isinstance(item, dict)
                and "path" in item
                and "sha256" in item
            ):

                entries.append((
                    item["path"],
                    item["sha256"]
                ))

            else:

                entries.extend(
                    collect_checksum_entries(item)
                )

    return entries

probe_entries = collect_checksum_entries(
    probe_checksums
)

assert len(probe_entries) == 18

for filename, expected in probe_entries:

    path = Path(filename)

    assert path.exists(), filename
    assert sha256(path) == expected

    print(path.name, "| VERIFIED")

print("\nVERIFYING HIDDEN-STATE ARRAYS")

extraction = audits[
    "lora_hidden_state_extraction_audit.json"
]

states = RESULTS / "hidden_states"

array_files = []

for model in extraction["model_results"]:

    condition = model["model_condition"]

    for suffix, hash_key in [
        ("last_target", "last_sha256"),
        ("mean_target", "mean_sha256")
    ]:

        path = states / f"{condition}_{suffix}.npy"

        assert sha256(path) == model[hash_key]

        array_files.append(path)

        print(path.name, "| VERIFIED")

assert len(array_files) == 10

metadata = states / "probe_metadata.jsonl"

assert sha256(metadata) == (
    extraction["probe_metadata_sha256"]
)

print(metadata.name, "| VERIFIED")

script_names = [
    "test_hidden_state_extraction_mlx.py",
    "compute_semantic_alignment.py",
    "analyze_semantic_robustness.py",
    "integrate_representation_ablation.py",
    "analyze_representation_relationships.py",
    "freeze_phase4_analysis.py"
]

script_files = [
    SCRIPTS / name
    for name in script_names
]

for path in script_files:
    assert path.exists(), str(path)

# Discover the full-extraction script by content.

extraction_scripts = []

for path in SCRIPTS.glob("*.py"):

    if path.name in script_names:
        continue

    text = path.read_text()

    if (
        "full_extraction_complete" in text
        and "lora_hidden_state_extraction_audit.json"
        in text
    ):

        extraction_scripts.append(path)

assert extraction_scripts, (
    "Full-extraction script not located"
)

script_files.extend(extraction_scripts)

manifest = {
    "phase": "4B",
    "step": 138,
    "model":
        "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    "framework": "MLX",
    "unique_words": 90,
    "discovery_words": 50,
    "specificity_control_words": 40,
    "neutral_probes": 1620,
    "contextual_probes": 1080,
    "total_probes": 2700,
    "matched_probe_groups": 450,
    "model_conditions":
        extraction["model_conditions"],
    "transformer_layers": list(range(28)),
    "adapted_layers": list(range(20, 28)),
    "hidden_size": 1536,
    "representation":
        "post_transformer_block_residual",
    "representation_dtype": "float32",
    "pooling_methods": [
        "last_target_token",
        "mean_target_tokens"
    ],
    "primary_pooling": "last_target_token",
    "primary_probe_family": "neutral",
    "primary_reference": "related_expression",
    "model_probe_combinations": 13500,
    "layerwise_observations": 378000,
    "representation_vectors": 756000,
    "cosine_comparisons": 630000,
    "semantic_alignment_records": 126000,
    "word_level_records": 50400,
    "robustness_records": 3072,
    "matched_subset_records": 1152,
    "integrated_word_condition_records": 360,
    "integrated_variables": 372,
    "relationship_records": 17280,
    "valid_relationship_records": 16992,
    "constant_outcome_records": 288,
    "correlation_methods": [
        "pearson",
        "spearman"
    ],
    "semantic_annotation_status":
        "mixed_existing_human_and_preliminary",
    "probe_dataset_files_verified": 18,
    "hidden_state_arrays_verified": 10,
    "analysis_scripts": [
        str(path) for path in script_files
    ],
    "inferential_tests_performed": False,
    "new_training_performed": False,
    "status": "phase4_analysis_frozen"
}

manifest_path = (
    PROTOCOLS / "lora_phase4_analysis_manifest.json"
)

manifest_path.write_text(
    json.dumps(manifest, indent=2) + "\n"
)

files = set(
    path for path in RESULTS.iterdir()
    if path.is_file()
)

files.update(array_files)
files.update(script_files)

files.update([
    metadata,
    probe_manifest_path,
    probe_checksums_path,
    manifest_path
])

for filename, _ in probe_entries:
    files.add(Path(filename))

checksums = {
    str(path): {
        "sha256": sha256(path),
        "size_bytes": path.stat().st_size
    }
    for path in sorted(files)
}

checksum_path = (
    PROTOCOLS /
    "lora_phase4_analysis_checksums.json"
)

checksum_path.write_text(
    json.dumps(checksums, indent=2) + "\n"
)

print("\nFINAL CHECKSUM VERIFICATION")

for filename, entry in checksums.items():

    path = Path(filename)

    assert sha256(path) == entry["sha256"]
    assert path.stat().st_size == entry["size_bytes"]

    print(path.name, "| VERIFIED")

total_bytes = sum(
    entry["size_bytes"]
    for entry in checksums.values()
)

print("\nFINAL VALIDATION")
print("=" * 70)

for key, value in manifest.items():

    if key != "analysis_scripts":
        print(key, ":", value)

print("Analysis scripts:", len(script_files))
print("Files checksummed:", len(checksums))
print("Files verified:", len(checksums))
print("Checksum mismatches:", 0)
print("Total bytes:", total_bytes)
print("Total GB:", round(total_bytes / 1e9, 3))

print("\nManifest:", manifest_path)
print("Checksums:", checksum_path)

print("STEP 138 COMPLETE")
