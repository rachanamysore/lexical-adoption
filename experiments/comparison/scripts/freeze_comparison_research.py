from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import csv
import subprocess
import platform
import sys
import importlib.metadata
import time

START = time.time()

ROOT = Path.home() / "lexical-adoption-comparison"
REPO = Path.home() / "lexical-adoption"
RESULTS = ROOT / "results"
PROTOCOLS = ROOT / "protocols"
FIGURES = ROOT / "figures"

COMMIT = "9ad3cac02f4270890b4fba1d1811710a0b5fa605"

MANIFEST = PROTOCOLS / "comparison_final_manifest.json"
CHECKSUMS = PROTOCOLS / "comparison_final_checksums.json"
AUDIT = PROTOCOLS / "comparison_final_freeze_audit.json"
MANIFEST_HASH = PROTOCOLS / "comparison_final_manifest.sha256"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(REPO), *args]
    )

def read_json(path):
    return json.loads(path.read_text())

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def write_json(path, obj):
    path.write_text(
        json.dumps(
            obj, indent=2, allow_nan=False
        ) + "\n"
    )

def resolve_source(relative):
    candidates = [
        ROOT / relative,
        RESULTS / relative,
        PROTOCOLS / relative,
        ROOT / "data" / relative,
        FIGURES / relative
    ]

    for path in candidates:
        if path.is_file():
            assert path.resolve().is_relative_to(ROOT.resolve())
            return path

    raise FileNotFoundError(relative)

print("=" * 80)
print("STEP 174 — FINAL REPRODUCIBILITY AUDIT")
print("=" * 80)

repo_status_before = git("status", "--porcelain")
head_before = git("rev-parse", "HEAD")

assert git(
    "rev-parse", COMMIT + "^{commit}"
).decode().strip() == COMMIT

# ==========================================================
# 1. VERIFY EVERY REQUIRED EXPERIMENTAL STAGE
# ==========================================================

required_audits = {
    "matched_comparison_manifest.json":
        "matched_dataset_prepared",
    "matched_inference_pilot_audit.json":
        "pilot_passed",
    "matched_behavioral_generation_audit.json":
        "matched_behavioral_generation_complete",
    "matched_behavioral_statistics_audit.json":
        "matched_behavioral_statistics_complete",
    "matched_semantic_review_preparation_audit.json":
        "matched_semantic_review_prepared",
    "matched_semantic_merge_audit.json":
        "matched_semantic_annotation_merge_complete",
    "matched_semantic_statistics_audit.json":
        "matched_semantic_statistics_complete",
    "matched_mechanistic_synthesis_audit.json":
        "matched_mechanistic_synthesis_complete",
    "matched_comparison_figure_generation_audit.json":
        "comparison_publication_figures_complete"
}

audits = {}
audit_checksums = {}
verified_outputs = {}
checksum_references = 0

for name, expected_status in required_audits.items():

    path = PROTOCOLS / name

    assert path.is_file(), str(path)

    audit = read_json(path)

    assert audit["status"] == expected_status, (
        name, audit["status"]
    )

    audits[name] = audit
    audit_checksums[name] = sha256(path)

    for relative, expected in audit.get(
        "output_checksums", {}
    ).items():

        source = resolve_source(relative)

        if isinstance(expected, dict):
            expected = expected["sha256"]

        actual = sha256(source)

        assert actual == expected, (
            name, relative, expected, actual
        )

        key = str(source.relative_to(ROOT))

        if key in verified_outputs:
            assert verified_outputs[key] == actual

        verified_outputs[key] = actual
        checksum_references += 1

    print(name, "| PASSED")

print("\nRequired stage audits:", len(audits))
print("Checksum references verified:", checksum_references)
print("Unique upstream outputs:", len(verified_outputs))

# ==========================================================
# 2. VERIFY FROZEN GIT SOURCE EVIDENCE
# ==========================================================

mechanistic = audits[
    "matched_mechanistic_synthesis_audit.json"
]

figure_audit = audits[
    "matched_comparison_figure_generation_audit.json"
]

dataset_audit = audits[
    "matched_comparison_manifest.json"
]

frozen_sources = {}

for source_map in [
    mechanistic["source_checksums"],
    figure_audit["additional_frozen_source_checksums"]
]:

    for relative, expected in source_map.items():

        actual = digest(
            git("show", f"{COMMIT}:{relative}")
        )

        assert actual == expected, relative

        frozen_sources[relative] = actual

assert mechanistic["source_tables"] == 49
assert len(mechanistic["source_checksums"]) == 49

dataset_source_checksums = dataset_audit.get(
    "source_checksums", {}
)

additional_dataset_sources = {}

for relative, expected in dataset_source_checksums.items():

    if isinstance(expected, dict):
        expected = expected.get("sha256")

    if not isinstance(expected, str):
        continue

    if len(expected) != 64:
        continue

    if not relative.startswith("experiments/"):
        continue

    actual = digest(
        git("show", f"{COMMIT}:{relative}")
    )

    assert actual == expected, relative

    additional_dataset_sources[relative] = actual
    frozen_sources[relative] = actual

print("\nFrozen mechanistic source tables: 49/49")
print(
    "Additional dataset sources verified:",
    len(additional_dataset_sources)
)
print("Total frozen Git sources verified:", len(frozen_sources))

# ==========================================================
# 3. VERIFY MATCHED EXPERIMENTAL DESIGN
# ==========================================================

conditions = [
    "low_freq_low_div",
    "low_freq_high_div",
    "high_freq_low_div",
    "high_freq_high_div"
]

contexts = ["shipping", "community events"]

behavior = read_jsonl(
    RESULTS / "matched_behavioral_scores.jsonl"
)

semantic = read_jsonl(
    RESULTS / "matched_semantic_scores.jsonl"
)

prompts = read_jsonl(
    ROOT / "data/matched_evaluation_prompts.jsonl"
)

demonstrations = read_jsonl(
    ROOT / "data/matched_demonstration_groups.jsonl"
)

icl_jobs = read_jsonl(
    ROOT / "data/matched_icl_jobs.jsonl"
)

lora_jobs = read_jsonl(
    ROOT / "data/matched_new_lora_jobs.jsonl"
)

assert len(behavior) == 1620
assert len(semantic) == 1620
assert len(prompts) == 180
assert len(demonstrations) == 360
assert len(icl_jobs) == 720
assert len(lora_jobs) == 450

words = {r["word"] for r in prompts}

assert len(words) == 90

assert {
    (r["word"], r["context"])
    for r in prompts
} == {
    (word, context)
    for word in words
    for context in contexts
}

assert len({
    r["comparison_prompt_id"]
    for r in prompts
}) == 180

assert sum(
    len(r["demonstrations"])
    for r in demonstrations
) == 3600

assert {
    (r["word"], r["model_condition"])
    for r in demonstrations
} == {
    (word, condition)
    for word in words
    for condition in conditions
}

for row in demonstrations:

    condition = row["model_condition"]

    expected_count = (
        4 if condition.startswith("low_freq")
        else 16
    )

    expected_diversity = (
        1 if condition.endswith("low_div")
        else 4
    )

    assert len(row["demonstrations"]) == expected_count

    assert len({
        d["context"]
        for d in row["demonstrations"]
    }) == expected_diversity

assert Counter(
    r["method"] for r in behavior
) == {
    "BASE": 180,
    "ICL": 720,
    "LoRA": 720
}

def outcome_key(row):
    return (
        row["method"],
        row["model_condition"],
        row["comparison_prompt_id"]
    )

behavior_lookup = {
    outcome_key(r): r
    for r in behavior
}

semantic_lookup = {
    outcome_key(r): r
    for r in semantic
}

assert len(behavior_lookup) == 1620
assert len(semantic_lookup) == 1620
assert set(behavior_lookup) == set(semantic_lookup)

for key, original in behavior_lookup.items():

    merged = semantic_lookup[key]

    for field, value in original.items():

        if field == "semantic_label":
            continue

        assert merged[field] == value, (
            key, field
        )

for method in ["ICL", "LoRA"]:

    for condition in conditions:

        selected = [
            r for r in behavior
            if r["method"] == method
            and r["model_condition"] == condition
        ]

        assert len(selected) == 180

        assert {
            (r["word"], r["context"])
            for r in selected
        } == {
            (word, context)
            for word in words
            for context in contexts
        }

assert not any(
    r["adopted"]
    for r in behavior
    if r["method"] == "BASE"
)

assert sum(r["adopted"] for r in behavior) == 803

print("\nMatched words: 90/90")
print("Evaluation contexts: 2/2")
print("Exposure conditions: 4/4")
print("Demonstration groups: 360/360")
print("Exposure demonstrations: 3600/3600")
print("Evaluation prompts: 180/180")
print("Matched responses: 1620/1620")
print("Duplicate outcomes: 0")
print("Original behavioral fields preserved: PASSED")

# ==========================================================
# 4. VERIFY SEMANTIC ANNOTATIONS
# ==========================================================

adopted = [
    r for r in semantic
    if r["adopted"]
]

nonadopted = [
    r for r in semantic
    if not r["adopted"]
]

assert len(adopted) == 803
assert len(nonadopted) == 817

assert Counter(
    r["semantic_label"] for r in adopted
) == {
    "CORRECT": 581,
    "INCORRECT": 88,
    "AMBIGUOUS": 134
}

assert Counter(
    r["semantic_annotation_type"]
    for r in adopted
) == {
    "human_recorded": 63,
    "preliminary_ai": 740
}

assert len({
    r["semantic_review_id"]
    for r in adopted
}) == 792

pending_cases = {
    r["semantic_review_id"]
    for r in adopted
    if r["semantic_annotation_type"] == "preliminary_ai"
}

assert len(pending_cases) == 729

for row in semantic:

    assert row["semantic_adopted"] == (
        row["adopted"]
        and row["semantic_label"] == "CORRECT"
    )

    assert row["semantic_adopted_inclusive"] == (
        row["adopted"]
        and row["semantic_label"] in {
            "CORRECT", "AMBIGUOUS"
        }
    )

    if row["semantic_annotation_type"] == "human_recorded":
        assert row["semantic_human_verified"] is True

    if row["semantic_annotation_type"] == "preliminary_ai":
        assert row["semantic_human_verified"] is False

assert sum(
    r["semantic_adopted"] for r in semantic
) == 581

assert sum(
    r["semantic_adopted_inclusive"]
    for r in semantic
) == 715

print("\nLexical adoptions: 803")
print("Unique semantic cases: 792")
print("Strict semantic adoptions: 581")
print("Inclusive semantic adoptions: 715")
print("Human-annotated responses: 63")
print("Preliminary annotated responses: 740")
print("Pending human-review cases: 729")
print("Semantic provenance validation: PASSED")

# ==========================================================
# 5. VERIFY STATISTICAL RESULTS
# ==========================================================

behavior_stats = read_csv(
    RESULTS / "matched_behavioral_statistics.csv"
)

semantic_stats = read_csv(
    RESULTS / "matched_semantic_statistics.csv"
)

assert len(behavior_stats) == 39
assert len(semantic_stats) == 84

def is_significant(row):
    return row["significant_holm"].strip().lower() == "true"

for records in [behavior_stats, semantic_stats]:

    for row in records:

        raw = float(row["p_value_raw"])
        adjusted = float(row["p_value_holm"])

        assert 0 <= raw <= 1
        assert 0 <= adjusted <= 1
        assert adjusted + 1e-12 >= raw

        assert is_significant(row) == (
            adjusted < 0.05
        )

        low = float(row["ci95_low_pp"])
        high = float(row["ci95_high_pp"])

        assert low <= high

behavior_significant = sum(
    is_significant(r)
    for r in behavior_stats
)

semantic_significant = sum(
    is_significant(r)
    for r in semantic_stats
)

assert behavior_significant == 23
assert semantic_significant == 51

assert len({
    (
        r["scope"],
        r["family"],
        r["contrast"]
    )
    for r in behavior_stats
}) == 39

assert len({
    (
        r["outcome"],
        r["scope"],
        r["family"],
        r["contrast"]
    )
    for r in semantic_stats
}) == 84

print("\nLexical statistical tests: 39/39")
print("Semantic statistical tests: 84/84")
print("Combined statistical tests: 123/123")
print("Significant lexical tests: 23")
print("Significant semantic tests: 51")
print("Combined significant tests: 74")
print("Combined non-significant tests: 49")
print("Statistical consistency: PASSED")

# ==========================================================
# 6. VERIFY MECHANISTIC EVIDENCE
# ==========================================================

inventory = read_csv(
    RESULTS / "matched_mechanistic_source_inventory.csv"
)

evidence = read_csv(
    RESULTS / "matched_mechanistic_source_evidence.csv"
)

profiles = read_csv(
    RESULTS / "matched_mechanistic_normalized_layer_profiles.csv"
)

matrix = read_csv(
    RESULTS / "matched_mechanistic_evidence_matrix.csv"
)

assert len(inventory) == 49
assert len(evidence) == 6549
assert len(profiles) == 88
assert len(matrix) == 8

assert Counter(
    r["method"] for r in profiles
) == {
    "ICL": 56,
    "LoRA": 32
}

assert not mechanistic["missing_source_tables"]
assert not mechanistic["layer_schema_review_required"]

profile_groups = {}

for row in profiles:

    key = (
        row["method"],
        row["effect_field"],
        row["profile_group"]
    )

    profile_groups.setdefault(key, []).append(row)

    assert abs(
        float(row["within_profile_normalized_effect"])
    ) <= 1 + 1e-12

assert len(profile_groups) == 6

for key, records in profile_groups.items():

    layers = {
        int(r["layer"])
        for r in records
    }

    expected = (
        set(range(28))
        if key[0] == "ICL"
        else set(range(20, 28))
    )

    assert layers == expected

    maximum = max(
        abs(
            float(r["within_profile_normalized_effect"])
        )
        for r in records
    )

    assert abs(maximum - 1) < 1e-10

print("\nMechanistic source tables: 49/49")
print("Original evidence records: 6549/6549")
print("Normalized layer profiles: 88/88")
print("Evidence matrix dimensions: 8/8")
print("Mechanistic validation: PASSED")

# ==========================================================
# 7. VERIFY PUBLICATION ARTIFACTS
# ==========================================================

from PIL import Image

assert figure_audit["total_figures"] == 16
assert figure_audit["total_figure_files"] == 48
assert figure_audit["publication_tables"] == 8

figure_records = figure_audit["figure_files"]

assert len(figure_records) == 48

assert Counter(
    r["format"] for r in figure_records
) == {
    "pdf": 16,
    "svg": 16,
    "png": 16
}

assert len({
    r["figure"] for r in figure_records
}) == 16

for record in figure_records:

    path = ROOT / record["path"]

    assert sha256(path) == record["sha256"]
    assert path.stat().st_size == record["size_bytes"]

    if record["format"] == "png":

        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:

            dpi = image.info["dpi"]

            assert abs(dpi[0] - 600) < 1
            assert abs(dpi[1] - 600) < 1

    elif record["format"] == "pdf":

        assert path.read_bytes().startswith(b"%PDF")

    elif record["format"] == "svg":

        assert "<svg" in path.read_text()

for record in figure_audit["table_files"]:

    path = ROOT / record["path"]

    assert sha256(path) == record["sha256"]

    assert len(read_csv(path)) == record["records"]

assert len(
    read_csv(FIGURES / "figure_captions.csv")
) == 16

print("\nPublication figures: 16/16")
print("Figure exports: 48/48")
print("PNG resolution: 600 DPI VERIFIED")
print("Publication tables: 8/8")
print("Figure captions: 16/16")
print("Publication artifact validation: PASSED")

# ==========================================================
# 8. VERIFY EXECUTION SCRIPTS
# ==========================================================

scripts = sorted(
    (ROOT / "scripts").rglob("*.py")
)

assert scripts

script_checksums = {}

for path in scripts:

    compile(
        path.read_text(),
        str(path),
        "exec"
    )

    script_checksums[
        str(path.relative_to(ROOT))
    ] = sha256(path)

script_hash_matches = {}

for name, audit in audits.items():

    expected = audit.get("script_sha256")

    if expected is None:
        expected = audit.get(
            "preparation_script_sha256"
        )

    if expected is None:
        continue

    matches = [
        relative
        for relative, actual in script_checksums.items()
        if actual == expected
    ]

    assert matches, (
        "Audited script checksum not found",
        name,
        expected
    )

    script_hash_matches[name] = matches

print("\nPython scripts syntax-checked:", len(scripts))
print("Audited script fingerprints:", len(script_hash_matches))

# ==========================================================
# 9. VERIFY LOCAL MODEL ADAPTER FINGERPRINTS
# ==========================================================

pilot = audits[
    "matched_inference_pilot_audit.json"
]

adapter_checksums = {}

for condition in conditions:

    directory = REPO / "adapters_v3" / condition

    config = directory / "adapter_config.json"
    weights = directory / "adapters.safetensors"

    expected = pilot["adapter_checksums"][condition]

    assert sha256(config) == (
        expected["configuration_sha256"]
    )

    assert sha256(weights) == (
        expected["weights_sha256"]
    )

    adapter_checksums[condition] = {
        "configuration_sha256": sha256(config),
        "weights_sha256": sha256(weights)
    }

print("\nOriginal adapter fingerprints: 4/4 PASSED")

# ==========================================================
# 10. RECORD SOFTWARE ENVIRONMENT
# ==========================================================

packages = {}

for name in [
    "mlx",
    "mlx-lm",
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "Pillow",
    "transformers",
    "safetensors",
    "huggingface-hub"
]:

    try:
        packages[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        packages[name] = None

environment = {
    "python_version": sys.version,
    "platform": platform.platform(),
    "machine": platform.machine(),
    "packages": packages,
    "base_model": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    "decoding": {
        "strategy": "greedy",
        "temperature": 0,
        "max_tokens": 100
    }
}

environment_path = (
    PROTOCOLS / "comparison_software_environment.json"
)

write_json(environment_path, environment)

requirements_path = (
    ROOT / "requirements-frozen.txt"
)

requirements_path.write_text(
    subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"],
        text=True
    )
)

# ==========================================================
# 11. CREATE COMPLETE FROZEN FILE INVENTORY
# ==========================================================

excluded = {
    MANIFEST,
    CHECKSUMS,
    AUDIT,
    MANIFEST_HASH
}

file_inventory = {}

for path in sorted(ROOT.rglob("*")):

    if not path.is_file():
        continue

    if path in excluded:
        continue

    relative = path.relative_to(ROOT)

    if any(
        part in {
            ".git",
            ".venv",
            "__pycache__",
            ".DS_Store",
            ".ipynb_checkpoints"
        }
        for part in relative.parts
    ):
        continue

    assert not path.is_symlink(), str(path)

    file_inventory[str(relative)] = {
        "sha256": sha256(path),
        "size_bytes": path.stat().st_size
    }

assert file_inventory

for relative, expected in verified_outputs.items():

    assert relative in file_inventory

    assert file_inventory[relative]["sha256"] == expected

for relative, expected in script_checksums.items():

    assert file_inventory[relative]["sha256"] == expected

total_bytes = sum(
    r["size_bytes"]
    for r in file_inventory.values()
)

oversized = [
    {
        "path": relative,
        "size_bytes": record["size_bytes"]
    }
    for relative, record in file_inventory.items()
    if record["size_bytes"] >= 100 * 1024 * 1024
]

write_json(CHECKSUMS, file_inventory)

print("\nFrozen local files:", len(file_inventory))
print("Total size (MiB):", round(total_bytes / 1024**2, 3))
print("Files >= 100 MiB:", len(oversized))

# ==========================================================
# 12. FINAL SCIENTIFIC RESULTS
# ==========================================================

method_results = {}

for method in ["BASE", "ICL", "LoRA"]:

    records = [
        r for r in semantic
        if r["method"] == method
    ]

    n = len(records)

    lexical = sum(r["adopted"] for r in records)
    strict = sum(r["semantic_adopted"] for r in records)

    inclusive = sum(
        r["semantic_adopted_inclusive"]
        for r in records
    )

    method_results[method] = {
        "responses": n,
        "lexical_adoptions": lexical,
        "lexical_adoption_percent": 100 * lexical / n,
        "strict_semantic_adoptions": strict,
        "strict_semantic_adoption_percent": 100 * strict / n,
        "inclusive_semantic_adoptions": inclusive,
        "inclusive_semantic_adoption_percent": (
            100 * inclusive / n
        ),
        "strict_conditional_precision_percent": (
            100 * strict / lexical
            if lexical else None
        )
    }

assert method_results["ICL"]["lexical_adoptions"] == 543
assert method_results["LoRA"]["lexical_adoptions"] == 260
assert method_results["ICL"]["strict_semantic_adoptions"] == 404
assert method_results["LoRA"]["strict_semantic_adoptions"] == 177

# ==========================================================
# 13. WRITE FINAL RESEARCH MANIFEST
# ==========================================================

manifest = {
    "project": (
        "The Dynamics of Lexical Adoption in Large Language Models"
    ),
    "comparison": "Matched ICL versus LoRA",
    "step": 174,
    "freeze_timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "source_commit": COMMIT,
    "experimental_design": {
        "unique_words": 90,
        "exposure_conditions": conditions,
        "evaluation_contexts": contexts,
        "primary_context": "shipping",
        "secondary_context": "community events",
        "demonstration_groups": 360,
        "demonstrations": 3600,
        "evaluation_prompts": 180,
        "new_generations": 1170,
        "reused_original_responses": 450,
        "total_responses": 1620
    },
    "method_results": method_results,
    "semantic_annotations": {
        "lexical_adoptions": 803,
        "unique_cases": 792,
        "correct_responses": 581,
        "incorrect_responses": 88,
        "ambiguous_responses": 134,
        "human_annotated_responses": 63,
        "preliminary_annotated_responses": 740,
        "pending_human_review_cases": 729,
        "status": "mixed_human_preliminary"
    },
    "statistics": {
        "lexical_tests": 39,
        "semantic_tests": 84,
        "total_tests": 123,
        "significant_tests": 74,
        "non_significant_tests": 49,
        "correction": "Holm within defined families",
        "unit_of_analysis": "word"
    },
    "mechanistic_evidence": {
        "source_tables": 49,
        "original_evidence_records": 6549,
        "layer_profile_records": 88,
        "evidence_matrix_dimensions": 8,
        "comparison_type": (
            "intervention_specific_evidence_synthesis"
        )
    },
    "publication_artifacts": {
        "main_figures": 10,
        "supplementary_figures": 6,
        "total_figures": 16,
        "figure_exports": 48,
        "formats": ["pdf", "svg", "png"],
        "png_dpi": 600,
        "publication_tables": 8,
        "visual_inspection_completed": False
    },
    "audit_checksums": audit_checksums,
    "verified_upstream_outputs": verified_outputs,
    "frozen_git_source_checksums": frozen_sources,
    "adapter_checksums": adapter_checksums,
    "script_checksums": script_checksums,
    "audited_script_matches": script_hash_matches,
    "software_environment": environment,
    "file_inventory": {
        "path": str(CHECKSUMS.relative_to(ROOT)),
        "sha256": sha256(CHECKSUMS),
        "files": len(file_inventory),
        "total_bytes": total_bytes,
        "oversized_files": oversized
    },
    "original_repository_modified": False,
    "new_training_performed_in_comparison": False,
    "git_commit": False,
    "git_push": False,
    "status": "comparison_research_frozen"
}

write_json(MANIFEST, manifest)

MANIFEST_HASH.write_text(
    sha256(MANIFEST)
    + "  "
    + MANIFEST.name
    + "\n"
)

# ==========================================================
# 14. INDEPENDENT READ-BACK VALIDATION
# ==========================================================

reloaded_inventory = read_json(CHECKSUMS)

assert reloaded_inventory == file_inventory

for relative, expected in reloaded_inventory.items():

    path = ROOT / relative

    assert path.is_file(), relative

    assert sha256(path) == expected["sha256"], relative

    assert path.stat().st_size == (
        expected["size_bytes"]
    )

reloaded_manifest = read_json(MANIFEST)

assert reloaded_manifest["file_inventory"]["sha256"] == (
    sha256(CHECKSUMS)
)

assert MANIFEST_HASH.read_text().split()[0] == (
    sha256(MANIFEST)
)

for relative, expected in frozen_sources.items():

    assert digest(
        git("show", f"{COMMIT}:{relative}")
    ) == expected

assert git("status", "--porcelain") == repo_status_before
assert git("rev-parse", "HEAD") == head_before

final_audit = {
    "step": 174,
    "source_commit": COMMIT,
    "required_stage_audits_verified": len(audits),
    "upstream_checksum_references_verified": (
        checksum_references
    ),
    "unique_upstream_outputs_verified": len(verified_outputs),
    "frozen_git_sources_verified": len(frozen_sources),
    "scripts_verified": len(script_checksums),
    "audited_script_fingerprints_verified": (
        len(script_hash_matches)
    ),
    "adapter_fingerprints_verified": 4,
    "matched_responses_verified": 1620,
    "statistical_tests_verified": 123,
    "mechanistic_evidence_records_verified": 6549,
    "figure_exports_verified": 48,
    "publication_tables_verified": 8,
    "frozen_files": len(file_inventory),
    "total_frozen_bytes": total_bytes,
    "oversized_files": oversized,
    "manifest_sha256": sha256(MANIFEST),
    "checksum_inventory_sha256": sha256(CHECKSUMS),
    "script_sha256": sha256(Path(__file__)),
    "semantic_annotation_status": "mixed_human_preliminary",
    "pending_human_review_cases": 729,
    "visual_figure_inspection_completed": False,
    "original_repository_modified": False,
    "new_training": False,
    "new_inference": False,
    "git_commit": False,
    "git_push": False,
    "runtime_seconds": round(time.time() - START, 3),
    "status": "comparison_final_freeze_complete"
}

write_json(AUDIT, final_audit)

print("\n" + "=" * 80)
print("FINAL REPRODUCIBILITY VALIDATION")
print("=" * 80)

print("Required stage audits: PASSED")
print("Upstream output checksums: PASSED")
print("Frozen Git source checksums: PASSED")
print("Matched experimental design: PASSED")
print("Behavioral preservation: PASSED")
print("Semantic annotation provenance: PASSED")
print("Statistical consistency: PASSED")
print("Mechanistic evidence: PASSED")
print("Publication artifacts: PASSED")
print("Script syntax and fingerprints: PASSED")
print("Adapter fingerprints: PASSED")
print("Software environment: RECORDED")
print("Final file inventory: VERIFIED")
print("Final manifest checksum: VERIFIED")
print("Frozen files:", len(file_inventory))
print("Frozen size (MiB):", round(total_bytes / 1024**2, 3))
print("Oversized files:", len(oversized))
print("Original repository modified: False")
print("New training: False")
print("New inference: False")
print("Git commit: False")
print("Git push: False")
print("Runtime:", final_audit["runtime_seconds"], "seconds")

print("\nFINAL SCIENTIFIC RESULTS")

for method, record in method_results.items():

    print(
        method,
        "| Lexical:",
        round(record["lexical_adoption_percent"], 2),
        "% | Strict semantic:",
        round(record["strict_semantic_adoption_percent"], 2),
        "% | Inclusive semantic:",
        round(record["inclusive_semantic_adoption_percent"], 2),
        "%"
    )

print("\nManifest:", MANIFEST)
print("Checksums:", CHECKSUMS)
print("Manifest fingerprint:", MANIFEST_HASH)
print("Final audit:", AUDIT)

print("\nSTEP 174 COMPLETE")
