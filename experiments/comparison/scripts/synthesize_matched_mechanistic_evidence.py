from pathlib import Path
from collections import Counter, defaultdict
import subprocess
import hashlib
import json
import csv
import io
import math
import time

START = time.time()

ROOT = Path.home() / "lexical-adoption-comparison"
REPO = Path.home() / "lexical-adoption"
RESULTS = ROOT / "results"
PROTOCOLS = ROOT / "protocols"

COMMIT = "9ad3cac02f4270890b4fba1d1811710a0b5fa605"

ICL = "experiments/icl/results/"
LORA = "experiments/lora/results/"

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(REPO), *args]
    )

def read_csv_bytes(data):
    return list(csv.DictReader(
        io.StringIO(data.decode("utf-8-sig"))
    ))

def read_csv(path):
    return read_csv_bytes(path.read_bytes())

def write_csv(path, rows):
    assert rows, str(path)
    fields = list(dict.fromkeys(
        k for row in rows for k in row
    ))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n"
    )

def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None

print("=" * 80)
print("STEP 172 — COMPLETE MECHANISTIC EVIDENCE SYNTHESIS")
print("=" * 80)

# ==========================================================
# 1. VERIFY PREVIOUS COMPARISON RESULTS
# ==========================================================

semantic_audit_path = (
    PROTOCOLS / "matched_semantic_statistics_audit.json"
)

semantic_audit = json.loads(
    semantic_audit_path.read_text()
)

assert semantic_audit["status"] == (
    "matched_semantic_statistics_complete"
)

assert semantic_audit["statistical_tests_completed"] == 84

behavior_audit_path = (
    PROTOCOLS / "matched_behavioral_statistics_audit.json"
)

behavior_audit = json.loads(
    behavior_audit_path.read_text()
)

assert behavior_audit["status"] == (
    "matched_behavioral_statistics_complete"
)

verified_comparison_sources = {}

for audit in [semantic_audit, behavior_audit]:

    for relative, expected in audit["output_checksums"].items():

        path = ROOT / relative

        if not path.exists():
            path = RESULTS / relative

        assert path.exists(), str(path)
        assert sha256(path) == expected, str(path)

        verified_comparison_sources[
            str(path.relative_to(ROOT))
        ] = expected

print(
    "Verified comparison result files:",
    len(verified_comparison_sources)
)

assert git(
    "rev-parse", COMMIT + "^{commit}"
).decode().strip() == COMMIT

repo_status_before = git(
    "status", "--porcelain"
)

head_before = git("rev-parse", "HEAD")

# ==========================================================
# 2. FROZEN SOURCE INVENTORY
# ==========================================================

tracked = set(
    git(
        "ls-tree", "-r", "--name-only", COMMIT
    ).decode().splitlines()
)

groups = {
    "icl_layer_causal": [
        ICL + "phase2/phase2_heldout_layer_sweep_all_layers.csv",
        ICL + "phase2/phase2_confirmation_26cases.csv",
        ICL + "phase2/phase2_confirmation_statistics.csv",
    ],
    "icl_component_causal": [
        ICL + "phase2/phase2_attn_mlp_all_results.csv",
        ICL + "phase2/phase2_final_component_bootstrap.csv",
    ],
    "icl_specificity": [
        ICL + "phase2/icl_phase2_crossword_delta_controls_56.csv",
        ICL + "phase2/icl_phase2_residual_specificity_controls_56.csv",
        ICL + "phase2/icl_phase2_scenariomatched_controls_54.csv",
        ICL + "phase2/icl_phase2_multidonor_controls_98.csv",
        ICL + "phase2/icl_phase2_crossscenario_delta_transfer.csv",
        ICL + "phase2/icl_phase2_crossword_patching_14cases.csv",
        ICL + "phase2/icl_phase2_shared_residual_component_transfers.csv",
    ],
    "icl_generation_validation": [
        ICL + "phase3/phase3_34_realcase_noop_controls.csv",
        ICL + "phase3/phase3_35_generation_summary.csv",
        ICL + "phase3/phase3_top1_rank_summary.csv",
        ICL + "phase3/quoted_prefix_summary.csv",
    ],
    "icl_representation": [
        ICL + "phase4/phase4_44A_layer_exposure_summary_280.csv",
        ICL + "phase4/phase4_44A_word_bootstrap_280.csv",
        ICL + "phase4/phase4_44C_layer_exposure_summary_224.csv",
        ICL + "phase4/phase4_44D_meaning_swap_summary.csv",
        ICL + "phase4/phase4_44E_donor_attraction_summary.csv",
        ICL + "phase4/phase4_45A_all_layer_profiles_28.csv",
        ICL + "phase4/phase4_45A_word_effect_correlations_24.csv",
    ],
    "icl_integrated_evidence": [
        ICL + "phase5/phase5_51A_cross_phase_evidence_matrix.csv",
        ICL + "phase5/phase5_51A_key_numerical_results.csv",
        ICL + "phase5/phase5_52_methodological_issues_register.csv",
        ICL + "phase5/phase5_52_phase1_design_correction.csv",
        ICL + "phase5/phase5_52_source_verification_checks.csv",
    ],
    "lora_layer_causal": [
        LORA + "phase5/lora_layer_statistics.csv",
        LORA + "phase5/lora_layer_21_vs_24_statistics.csv",
        LORA + "phase5/lora_layer_word_effects.csv",
    ],
    "lora_component_causal": [
        LORA + "phase5/lora_projection_statistics.csv",
        LORA + "phase5/lora_projection_component_summary.csv",
        LORA + "phase5/lora_projection_statistical_ranking.csv",
    ],
    "lora_specificity": [
        LORA + "phase5/lora_specificity_statistics.csv",
        LORA + "phase5/lora_specificity_token_matched_summary.csv",
    ],
    "lora_generation_validation": [
        LORA + "phase5/lora_free_generation_statistics.csv",
        LORA + "phase5/lora_free_generation_statistical_summary.csv",
        LORA + "phase5/lora_semantic_generation_statistics.csv",
        LORA + "phase5/lora_semantic_generation_condition_summary.csv",
    ],
    "lora_representation": [
        LORA + "phase5/lora_semantic_representation_statistics.csv",
        LORA + "phase5/lora_semantic_representation_peak_layers.csv",
        LORA + "phase5/lora_semantic_representation_sensitivity_summary.csv",
        LORA + "phase5/lora_representation_relationship_statistics.csv",
        LORA + "phase5/lora_sensitivity_baseline_probability_adjustment.csv",
        LORA + "phase5/lora_sensitivity_target_token_length_adjustment.csv",
    ],
    "lora_integrated_evidence": [
        LORA + "phase5/lora_phase5_all_statistical_tests.csv",
        LORA + "phase5/lora_phase5_statistical_family_summary.csv",
        LORA + "phase5/lora_sensitivity_training_exposure_and_optimization_step_audit.csv",
    ]
}

source_tables = {}
source_inventory = []
missing_sources = []

for group, paths in groups.items():

    for path in paths:

        if path not in tracked:
            missing_sources.append({
                "group": group,
                "path": path
            })
            continue

        data = git("show", f"{COMMIT}:{path}")
        records = read_csv_bytes(data)

        assert records, path

        source_tables[path] = records

        source_inventory.append({
            "group": group,
            "method": group.split("_")[0].upper(),
            "source_commit": COMMIT,
            "source_path": path,
            "sha256": digest(data),
            "records": len(records),
            "columns": json.dumps(list(records[0]))
        })

        print(
            group,
            "|", Path(path).name,
            "|", len(records), "rows"
        )

assert not missing_sources, json.dumps(
    missing_sources, indent=2
)

assert len(source_inventory) == len(source_tables)

print("\nFrozen source tables:", len(source_tables))

# ==========================================================
# 3. FREEZE COMPARATIVE SYNTHESIS PROTOCOL
# ==========================================================

protocol = {
    "step": 172,
    "source_commit": COMMIT,
    "analysis_type": "cross_method_evidence_synthesis",
    "matched_behavioral_design": {
        "words": 90,
        "contexts": ["shipping", "community events"],
        "conditions": 4,
        "total_responses": 1620
    },
    "mechanistic_source_designs": {
        "ICL": "activation_patching_and_residual_transfer",
        "LoRA": "reversible_adapter_ablation"
    },
    "comparison_rules": {
        "raw_causal_effects": "within_method_only",
        "normalized_layer_profiles": "within_source_profile_only",
        "representation_metrics": "retain_original_definitions",
        "statistical_results": "retain_original_correction_families",
        "behavioral_comparisons": "matched_word_level_analysis",
        "semantic_results": "mixed_human_preliminary"
    },
    "new_cross_method_mechanistic_hypothesis_tests": False,
    "new_training": False,
    "new_inference": False
}

protocol_path = (
    PROTOCOLS / "matched_mechanistic_synthesis_protocol.json"
)

write_json(protocol_path, protocol)

# ==========================================================
# 4. PRESERVE ALL ORIGINAL NUMERICAL EVIDENCE
# ==========================================================

evidence_records = []

for source in source_inventory:

    path = source["source_path"]

    for index, row in enumerate(
        source_tables[path], start=1
    ):

        evidence_records.append({
            "method": source["method"],
            "evidence_group": source["group"],
            "source_path": path,
            "source_sha256": source["sha256"],
            "source_record_number": index,
            "original_record_json": json.dumps(
                row, ensure_ascii=False
            )
        })

assert len(evidence_records) == sum(
    r["records"] for r in source_inventory
)

print("\nPreserved source evidence rows:", len(evidence_records))

# ==========================================================
# 5. LAYER-WISE CAUSAL PROFILE SYNTHESIS
# ==========================================================

layer_profiles = []
layer_schema = []

layer_paths = [
    ICL + "phase2/phase2_heldout_layer_sweep_all_layers.csv",
    LORA + "phase5/lora_layer_statistics.csv"
]


for path in layer_paths:

    table = source_tables[path]
    fields = list(table[0])

    method = "ICL" if "/icl/" in path else "LoRA"

    if method == "ICL":
        layer_field = "layer"
        effect_fields = [
            "rescue_nats",
            "suppression_nats"
        ]
        grouping_fields = []
        required = [
            "word",
            "pair_id",
            layer_field,
            *effect_fields
        ]
    else:
        layer_field = "ablated_layer"
        effect_fields = ["mean_effect"]
        grouping_fields = ["model_condition"]
        required = [
            layer_field,
            "model_condition",
            "unique_words",
            "mean_effect"
        ]

    assert all(f in fields for f in required), (
        method, fields
    )

    layer_schema.append({
        "method": method,
        "source_path": path,
        "layer_field": layer_field,
        "candidate_effect_fields": json.dumps(effect_fields),
        "grouping_fields": json.dumps(grouping_fields),
        "all_source_columns": json.dumps(fields),
        "profile_status": "recognized_schema"
    })

    if method == "ICL":

        assert len(table) == 728

        assert {
            int(row[layer_field]) for row in table
        } == set(range(28))

        assert len({
            (row["pair_id"], row[layer_field])
            for row in table
        }) == 728

        assert len({
            row["pair_id"] for row in table
        }) == 26

    else:

        assert len(table) == 32

        assert len({
            (row["model_condition"], row[layer_field])
            for row in table
        }) == 32

        assert {
            int(row[layer_field]) for row in table
        } == set(range(20, 28))

        assert len({
            row["model_condition"] for row in table
        }) == 4

    for effect_field in effect_fields:

        grouped = defaultdict(list)

        for row in table:

            layer = number(row[layer_field])
            effect = number(row[effect_field])

            assert layer is not None
            assert effect is not None
            assert layer == int(layer)

            group = tuple(
                row[f] for f in grouping_fields
            )

            grouped[(group, int(layer))].append(row)

        profiles = defaultdict(dict)

        for (group, layer), records in grouped.items():

            if method == "ICL":

                by_word = defaultdict(list)

                for row in records:

                    by_word[row["word"]].append(
                        float(row[effect_field])
                    )

                word_means = [
                    sum(values) / len(values)
                    for values in by_word.values()
                ]

                mean = sum(word_means) / len(word_means)
                unique_words = len(word_means)

                aggregation = (
                    "mean_within_word_then_across_words"
                )

            else:

                assert len(records) == 1

                mean = float(records[0][effect_field])

                unique_words = int(
                    records[0]["unique_words"]
                )

                aggregation = (
                    "original_published_word_weighted_mean"
                )

            profiles[group][layer] = {
                "mean": mean,
                "source_rows": len(records),
                "unique_words": unique_words,
                "aggregation": aggregation
            }

        for group, layers in profiles.items():

            expected_layers = (
                set(range(28))
                if method == "ICL"
                else set(range(20, 28))
            )

            assert set(layers) == expected_layers

            maximum = max(
                abs(x["mean"]) for x in layers.values()
            )

            assert maximum > 0

            for layer, item in sorted(layers.items()):

                layer_profiles.append({
                    "method": method,
                    "source_path": path,
                    "effect_field": effect_field,
                    "profile_group": json.dumps(
                        dict(zip(grouping_fields, group))
                    ),
                    "layer": layer,
                    "source_rows": item["source_rows"],
                    "unique_words": item["unique_words"],
                    "descriptive_mean": item["mean"],
                    "within_profile_normalized_effect": (
                        item["mean"] / maximum
                    ),
                    "profile_layers": len(layers),
                    "aggregation": item["aggregation"],
                    "comparison_type": (
                        "within_source_descriptive"
                    )
                })

assert len(layer_profiles) == 88

assert Counter(
    row["method"] for row in layer_profiles
) == {
    "ICL": 56,
    "LoRA": 32
}

print("Layer profile records:", len(layer_profiles))

# ==========================================================
# 6. COMPONENT AND SPECIFICITY EVIDENCE
# ==========================================================

component_records = []
specificity_records = []
representation_records = []
generation_records = []

for source in source_inventory:

    group = source["group"]
    path = source["source_path"]

    destination = None

    if group.endswith("component_causal"):
        destination = component_records
    elif group.endswith("specificity"):
        destination = specificity_records
    elif group.endswith("representation"):
        destination = representation_records
    elif group.endswith("generation_validation"):
        destination = generation_records

    if destination is None:
        continue

    for index, row in enumerate(
        source_tables[path], start=1
    ):

        destination.append({
            "method": source["method"],
            "evidence_group": group,
            "source_path": path,
            "source_record_number": index,
            "source_record_json": json.dumps(
                row, ensure_ascii=False
            )
        })

assert component_records
assert specificity_records
assert representation_records
assert generation_records

print("Component evidence rows:", len(component_records))
print("Specificity evidence rows:", len(specificity_records))
print("Representation evidence rows:", len(representation_records))
print("Generation validation rows:", len(generation_records))

# ==========================================================
# 7. MATCHED BEHAVIORAL AND SEMANTIC EVIDENCE
# ==========================================================

behavior_stats = read_csv(
    RESULTS / "matched_behavioral_statistics.csv"
)

semantic_stats = read_csv(
    RESULTS / "matched_semantic_statistics.csv"
)

assert len(behavior_stats) == 39
assert len(semantic_stats) == 84

matched_evidence = []

for outcome, records in [
    ("lexical_adoption", behavior_stats),
    ("semantic_adoption", semantic_stats)
]:

    for row in records:

        matched_evidence.append({
            "analysis": outcome,
            **row
        })

assert len(matched_evidence) == 123

key_results = []

for row in matched_evidence:

    if row["scope"] != "pooled":
        continue

    if row["family"] != "direct_method":
        continue

    key_results.append({
        "analysis": row["analysis"],
        "outcome": row.get("outcome", "lexical_adoption"),
        "contrast": row["contrast"],
        "effect_pp": row["effect_percentage_points"],
        "ci95_low_pp": row["ci95_low_pp"],
        "ci95_high_pp": row["ci95_high_pp"],
        "p_value_holm": row["p_value_holm"],
        "significant_holm": row["significant_holm"]
    })

assert key_results

# ==========================================================
# 8. SOURCE-GROUNDED SCIENTIFIC EVIDENCE MATRIX
# ==========================================================

def references(group):

    paths = [
        r["source_path"]
        for r in source_inventory
        if r["group"] == group
    ]

    assert paths, group

    return ";".join(paths)

matrix = [
    {
        "dimension": "learning_mechanism",
        "icl_design": "Temporary conditioning on demonstrations",
        "lora_design": "Persistent low-rank parameter adaptation",
        "comparison_status": "conceptual_comparison",
        "icl_sources": references("icl_integrated_evidence"),
        "lora_sources": references("lora_integrated_evidence"),
        "interpretation": (
            "The methods implement distinct routes to lexical "
            "adoption through context and adapted parameters."
        )
    },
    {
        "dimension": "layer_localization",
        "icl_design": "Layer-wise activation patching",
        "lora_design": "Layer-wise adapter ablation",
        "comparison_status": "within_method_causal_profiles",
        "icl_sources": references("icl_layer_causal"),
        "lora_sources": references("lora_layer_causal"),
        "interpretation": (
            "Layer localization can be compared descriptively "
            "while retaining intervention-specific effect definitions."
        )
    },
    {
        "dimension": "attention_and_mlp",
        "icl_design": "Component-level activation interventions",
        "lora_design": "Attention and MLP projection adapter ablation",
        "comparison_status": "component_level_evidence_synthesis",
        "icl_sources": references("icl_component_causal"),
        "lora_sources": references("lora_component_causal"),
        "interpretation": (
            "Component interventions address different causal "
            "questions and do not establish equivalent effect sizes."
        )
    },
    {
        "dimension": "lexical_specificity",
        "icl_design": "Cross-word and residual transfer controls",
        "lora_design": "Target versus control continuation contrasts",
        "comparison_status": "control_design_comparison",
        "icl_sources": references("icl_specificity"),
        "lora_sources": references("lora_specificity"),
        "interpretation": (
            "Both experiment families evaluate specificity "
            "using their own control constructions."
        )
    },
    {
        "dimension": "generation_validation",
        "icl_design": "Patched free generation and ranking controls",
        "lora_design": "Free generation under adapter ablation",
        "comparison_status": "intervention_specific_behavior",
        "icl_sources": references("icl_generation_validation"),
        "lora_sources": references("lora_generation_validation"),
        "interpretation": (
            "Generation outcomes complement teacher-forced "
            "causal measurements."
        )
    },
    {
        "dimension": "semantic_representation",
        "icl_design": "Exposure alignment and donor-based controls",
        "lora_design": "Relative semantic alignment against controls",
        "comparison_status": "metric_specific_representation_evidence",
        "icl_sources": references("icl_representation"),
        "lora_sources": references("lora_representation"),
        "interpretation": (
            "Representational evidence is retained in its "
            "original metric and experimental setting."
        )
    },
    {
        "dimension": "matched_lexical_adoption",
        "icl_design": "Matched target-specific demonstrations",
        "lora_design": "Matched per-word training exposure material",
        "comparison_status": "paired_word_level_comparison",
        "icl_sources": "results/matched_behavioral_statistics.csv",
        "lora_sources": "results/matched_behavioral_statistics.csv",
        "interpretation": (
            "Direct behavioral contrasts use the same 90 words "
            "and two evaluation contexts."
        )
    },
    {
        "dimension": "matched_semantic_adoption",
        "icl_design": "Matched generated responses",
        "lora_design": "Matched generated responses",
        "comparison_status": "preliminary_paired_word_comparison",
        "icl_sources": "results/matched_semantic_statistics.csv",
        "lora_sources": "results/matched_semantic_statistics.csv",
        "interpretation": (
            "Semantic comparisons preserve human and preliminary "
            "annotation provenance."
        )
    }
]

# ==========================================================
# 9. VERIFIED LORA STATISTICAL FINDINGS
# ==========================================================

lora_family_path = (
    LORA + "phase5/lora_phase5_statistical_family_summary.csv"
)

lora_families = source_tables[lora_family_path]

lora_findings = []

for index, row in enumerate(lora_families, start=1):

    lora_findings.append({
        "source_path": lora_family_path,
        "source_record_number": index,
        **row
    })

icl_key_path = (
    ICL + "phase5/phase5_51A_key_numerical_results.csv"
)

icl_findings = []

for index, row in enumerate(
    source_tables[icl_key_path], start=1
):

    icl_findings.append({
        "source_path": icl_key_path,
        "source_record_number": index,
        **row
    })

print("\nICL KEY NUMERICAL FINDINGS")

for row in icl_findings:
    print(json.dumps(row, ensure_ascii=False))

print("\nLORA STATISTICAL FAMILY FINDINGS")

for row in lora_findings:
    print(json.dumps(row, ensure_ascii=False))

# ==========================================================
# 10. EXPORT ALL SYNTHESIS ARTIFACTS
# ==========================================================

outputs = {
    "matched_mechanistic_source_inventory.csv":
        source_inventory,
    "matched_mechanistic_source_evidence.csv":
        evidence_records,
    "matched_mechanistic_layer_schema.csv":
        layer_schema,
    "matched_mechanistic_component_evidence.csv":
        component_records,
    "matched_mechanistic_specificity_evidence.csv":
        specificity_records,
    "matched_mechanistic_representation_evidence.csv":
        representation_records,
    "matched_mechanistic_generation_evidence.csv":
        generation_records,
    "matched_mechanistic_behavioral_semantic_evidence.csv":
        matched_evidence,
    "matched_mechanistic_key_behavioral_results.csv":
        key_results,
    "matched_mechanistic_evidence_matrix.csv":
        matrix,
    "matched_mechanistic_icl_key_findings.csv":
        icl_findings,
    "matched_mechanistic_lora_family_findings.csv":
        lora_findings
}

if layer_profiles:
    outputs[
        "matched_mechanistic_normalized_layer_profiles.csv"
    ] = layer_profiles

output_checksums = {}
output_counts = {}

for filename, records in outputs.items():

    path = RESULTS / filename

    write_csv(path, records)

    assert len(read_csv(path)) == len(records)

    relative = str(path.relative_to(ROOT))

    output_checksums[relative] = sha256(path)
    output_counts[relative] = len(records)

    print(filename, "|", len(records), "rows | SAVED")

# ==========================================================
# 11. SCIENTIFIC SYNTHESIS DOCUMENT
# ==========================================================

report_path = (
    RESULTS / "matched_mechanistic_synthesis.md"
)

lines = [
    "# Cross-method mechanistic evidence synthesis",
    "",
    "## Experimental foundation",
    "",
    f"Frozen source commit: `{COMMIT}`.",
    "",
    "The matched behavioral experiment contains 90 invented "
    "words, four exposure conditions, two evaluation contexts "
    "and 1,620 responses.",
    "",
    "## Matched behavioral and semantic results",
    "",
    "| Outcome | Contrast | Effect (pp) | 95% CI | Holm p |",
    "|---|---|---:|---|---:|"
]

for row in key_results:

    lines.append(
        f'| {row["outcome"]} '
        f'| {row["contrast"]} '
        f'| {float(row["effect_pp"]):.3f} '
        f'| [{float(row["ci95_low_pp"]):.3f}, '
        f'{float(row["ci95_high_pp"]):.3f}] '
        f'| {float(row["p_value_holm"]):.6f} |'
    )

lines += [
    "",
    "Semantic outcomes retain preliminary annotation status.",
    "",
    "## Mechanistic comparison",
    ""
]

for row in matrix:

    lines.extend([
        "### " + row["dimension"].replace("_", " ").title(),
        "",
        "**ICL:** " + row["icl_design"],
        "",
        "**LoRA:** " + row["lora_design"],
        "",
        row["interpretation"],
        ""
    ])

lines += [
    "## Original ICL numerical findings",
    ""
]

for row in icl_findings:

    lines.append(
        "- " + "; ".join(
            f"{k}: {v}"
            for k, v in row.items()
            if k not in {
                "source_path",
                "source_record_number"
            }
        )
    )

lines += [
    "",
    "## Original LoRA statistical family findings",
    ""
]

for row in lora_findings:

    lines.append(
        "- " + "; ".join(
            f"{k}: {v}"
            for k, v in row.items()
            if k not in {
                "source_path",
                "source_record_number"
            }
        )
    )

lines += [
    "",
    "## Reproducibility",
    "",
    "Original numerical evidence is preserved with source paths, "
    "record numbers and SHA-256 fingerprints.",
    "",
    "Normalized layer profiles are descriptive within-source "
    "profiles, not common causal effect sizes.",
    "",
    "No new model training, inference or cross-method "
    "mechanistic hypothesis testing was performed.",
    ""
]

report_path.write_text("\n".join(lines))

output_checksums[
    str(report_path.relative_to(ROOT))
] = sha256(report_path)

# ==========================================================
# 12. FINAL VALIDATION
# ==========================================================

for source in source_inventory:

    data = git(
        "show",
        f'{COMMIT}:{source["source_path"]}'
    )

    assert digest(data) == source["sha256"]

for relative, expected in verified_comparison_sources.items():

    assert sha256(ROOT / relative) == expected

for relative, expected in output_checksums.items():

    assert sha256(ROOT / relative) == expected

assert git("status", "--porcelain") == repo_status_before
assert git("rev-parse", "HEAD") == head_before

unresolved_layer_schemas = [
    r["method"]
    for r in layer_schema
    if r["profile_status"] != "recognized_schema"
]

audit = {
    "step": 172,
    "source_commit": COMMIT,
    "protocol_sha256": sha256(protocol_path),
    "semantic_statistics_audit_sha256": sha256(
        semantic_audit_path
    ),
    "behavioral_statistics_audit_sha256": sha256(
        behavior_audit_path
    ),
    "verified_comparison_sources": verified_comparison_sources,
    "source_tables": len(source_inventory),
    "source_evidence_records": len(evidence_records),
    "source_checksums": {
        r["source_path"]: r["sha256"]
        for r in source_inventory
    },
    "missing_source_tables": missing_sources,
    "layer_profile_records": len(layer_profiles),
    "layer_schema_review_required": unresolved_layer_schemas,
    "component_evidence_records": len(component_records),
    "specificity_evidence_records": len(specificity_records),
    "representation_evidence_records": len(representation_records),
    "generation_evidence_records": len(generation_records),
    "matched_statistical_evidence_records": len(matched_evidence),
    "evidence_matrix_dimensions": len(matrix),
    "icl_key_findings": len(icl_findings),
    "lora_statistical_family_findings": len(lora_findings),
    "output_counts": output_counts,
    "output_checksums": output_checksums,
    "script_sha256": sha256(Path(__file__)),
    "semantic_annotation_status": "mixed_human_preliminary",
    "new_training": False,
    "new_inference": False,
    "new_mechanistic_hypothesis_tests": False,
    "original_repository_modified": False,
    "git_commit": False,
    "git_push": False,
    "runtime_seconds": round(time.time() - START, 3),
    "status": (
        "matched_mechanistic_synthesis_complete"
        if not unresolved_layer_schemas
        else "matched_mechanistic_synthesis_schema_review_required"
    )
}

audit_path = (
    PROTOCOLS / "matched_mechanistic_synthesis_audit.json"
)

write_json(audit_path, audit)

print("\n" + "=" * 80)
print("FINAL VALIDATION")
print("=" * 80)

print("Frozen source checksums: PASSED")
print("Previous comparison checksums: PASSED")
print("New output checksums: PASSED")
print("Frozen source tables:", len(source_inventory))
print("Missing source tables:", len(missing_sources))
print("Original numerical evidence rows:", len(evidence_records))
print("Layer profile records:", len(layer_profiles))
print("Layer schema review required:", unresolved_layer_schemas)
print("Component evidence rows:", len(component_records))
print("Specificity evidence rows:", len(specificity_records))
print("Representation evidence rows:", len(representation_records))
print("Generation evidence rows:", len(generation_records))
print("Matched statistical evidence: 123/123")
print("Evidence matrix dimensions:", len(matrix))
print("ICL key numerical findings:", len(icl_findings))
print("LoRA statistical family findings:", len(lora_findings))
print("Output artifacts:", len(output_checksums))
print("Original repository modified: False")
print("New training: False")
print("New inference: False")
print("Git commit: False")
print("Git push: False")
print("Runtime:", audit["runtime_seconds"], "seconds")
print("Audit:", audit_path)

if unresolved_layer_schemas:
    print("\nLAYER SCHEMA REVIEW REQUIRED")
    for row in layer_schema:
        print(json.dumps(row, indent=2))
else:
    print("\nSTEP 172 COMPLETE")
