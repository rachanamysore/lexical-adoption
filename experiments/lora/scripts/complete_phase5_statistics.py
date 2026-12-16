from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

ROOT = Path("experiments/lora")
PROTOCOL = ROOT / "protocols/phase5"
OUT = ROOT / "results/phase5"

OUT.mkdir(parents=True, exist_ok=True)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def heading(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)

protocol_path = PROTOCOL / "lora_phase5_statistical_protocol.json"
protocol_hash = sha256(protocol_path)

assert protocol_hash == (
    PROTOCOL / "lora_phase5_statistical_protocol.sha256"
).read_text().split()[0]

protocol = json.loads(protocol_path.read_text())
methods = protocol["statistical_methods"]

B = methods["bootstrap_resamples"]
P = methods["permutation_resamples"]
SEED = methods["random_seed"]
ALPHA = methods["alpha"]

assert B == P == 10000
assert SEED == 42

families = {
    f["family_id"]: f
    for f in protocol["comparison_families"]
}

assert sum(
    f["expected_tests"] for f in families.values()
) == 303

rng = np.random.default_rng(SEED)
checksums = {}
sources = {}
tables = {}

def save(name, frame):
    path = OUT / name
    frame.to_csv(path, index=False)
    checksums[str(path)] = sha256(path)
    print("Saved:", path, "| Records:", len(frame))
    return path

heading("MASTER STATISTICAL ANALYSIS — STEPS 153–155")

for name, source in protocol["source_audit"].items():
    path = Path(source["path"])
    assert sha256(path) == source["sha256"], name

    if path.suffix == ".csv":
        frame = pd.read_csv(path)
    else:
        frame = pd.read_json(path, lines=True)

    assert len(frame) == source["records"], name

    sources[name] = frame

print("Frozen protocol checksum: PASSED")
print("Source checksums: 12/12 PASSED")

data = sources["integrated_dataset"]

assert data.shape == (360, 372)
assert data["word"].nunique() == 90
assert not data.duplicated(
    ["model_condition", "word"]
).any()

conditions = families["F09"]["conditions"]
layers = families["F09"]["layers"]

assert len(conditions) == 4
assert layers == list(range(20, 28))

# Verify previous statistical results before continuing.

previous_audits = [
    "lora_factorial_statistics_audit.json",
    "lora_layer_statistics_audit.json",
    "lora_projection_statistics_audit.json",
    "lora_specificity_statistics_audit.json",
    "lora_free_generation_statistics_audit.json",
    "lora_semantic_generation_statistics_audit.json",
    "lora_semantic_representation_statistics_audit.json"
]

previous_families = {}
previous_checksums = {}

for filename in previous_audits:

    path = OUT / filename
    audit = json.loads(path.read_text())

    assert audit["protocol_sha256"] == protocol_hash

    for file, expected in audit["output_checksums"].items():
        assert sha256(file) == expected, file
        previous_checksums[file] = expected

    previous_checksums[str(path)] = sha256(path)

    if audit.get("family_id") == "F01":
        previous_families["F01"] = {
            "tests": audit["completed_tests"],
            "significant": audit["significant_tests"],
            "correction": audit["correction"]
        }
    else:
        for key, value in audit["families"].items():
            assert key not in previous_families
            previous_families[key] = value

assert len(previous_families) == 8

assert sum(
    v["tests"] for v in previous_families.values()
) == 207

print("Previous statistical families: 8/8 VERIFIED")
print("Previous statistical tests: 207/207 VERIFIED")

# ============================================================
# STEP 153 — REPRESENTATION RELATIONSHIPS
# ============================================================

heading("STEP 153 — REPRESENTATION RELATIONSHIPS")

def correlation(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 3:
        return np.nan

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    return float(np.corrcoef(x, y)[0, 1])

def spearman(x, y):
    return correlation(rankdata(x), rankdata(y))

def relationship_statistics(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)

    eligible = len(x)
    x = x[mask]
    y = y[mask]

    n = len(x)

    result = {
        "eligible_words": eligible,
        "paired_words": n,
        "missing_words": eligible - n,
        "spearman_rho": np.nan,
        "pearson_r": np.nan,
        "ci95_low": np.nan,
        "ci95_high": np.nan,
        "p_value_raw": np.nan,
        "valid_bootstrap_resamples": 0,
        "status": "valid"
    }

    if n < 3:
        result["status"] = "insufficient_pairs"
        return result

    if np.std(x) == 0:
        result["status"] = "constant_representation"
        return result

    if np.std(y) == 0:
        result["status"] = "constant_outcome"
        return result

    rx = rankdata(x)
    ry = rankdata(y)

    rx = rx - rx.mean()
    ry = ry - ry.mean()

    denominator = np.linalg.norm(rx) * np.linalg.norm(ry)

    observed = float(np.dot(rx, ry) / denominator)

    extreme = 0

    for start in range(0, P, 500):

        size = min(500, P - start)

        permutations = np.argsort(
            rng.random((size, n)), axis=1
        )

        null = (
            ry[permutations] @ rx
        ) / denominator

        extreme += int(
            (
                np.abs(null) >=
                abs(observed) - 1e-12
            ).sum()
        )

    bootstrap = []

    for start in range(0, B, 500):

        size = min(500, B - start)
        indices = rng.integers(0, n, size=(size, n))

        bx = rankdata(x[indices], axis=1)
        by = rankdata(y[indices], axis=1)

        bx -= bx.mean(axis=1, keepdims=True)
        by -= by.mean(axis=1, keepdims=True)

        numerator = (bx * by).sum(axis=1)

        denom = np.sqrt(
            (bx ** 2).sum(axis=1) *
            (by ** 2).sum(axis=1)
        )

        valid = denom > 0

        bootstrap.extend(
            (numerator[valid] / denom[valid]).tolist()
        )

    result.update({
        "spearman_rho": observed,
        "pearson_r": correlation(x, y),
        "p_value_raw": (extreme + 1) / (P + 1),
        "valid_bootstrap_resamples": len(bootstrap)
    })

    if bootstrap:
        low, high = np.quantile(
            bootstrap, [0.025, 0.975]
        )
        result["ci95_low"] = float(low)
        result["ci95_high"] = float(high)

    return result

relationship_rows = []
relationship_pairs = []
new_families = {}

for family_id in ["F09", "F10"]:

    family = families[family_id]

    assert family["correction"] == "fdr_bh"

    rows = []

    for condition in family["conditions"]:

        subset = data[
            data["model_condition"] == condition
        ].copy()

        if family_id == "F10":
            subset = subset[
                subset["word_group"] == "discovery"
            ]

        subset = subset.sort_values("word")

        expected_words = 90 if family_id == "F09" else 50

        assert len(subset) == expected_words

        for layer in family["layers"]:

            representation = (
                f'{family["probe_family"]}_'
                f'{family["pooling"]}_'
                f'layer_{layer}_'
                f'{family["representation_metric"]}'
            )

            if family_id == "F09":
                outcomes = family["outcomes"]
            else:
                outcomes = [
                    f"layer_{layer}_normalized_ablation"
                ]

            for outcome in outcomes:

                x = subset[representation]
                y = subset[outcome]

                stats = relationship_statistics(x, y)

                rows.append({
                    "family_id": family_id,
                    "model_condition": condition,
                    "layer": layer,
                    "population": family["population"],
                    "representation": representation,
                    "outcome": outcome,
                    **stats
                })

                for word, xv, yv in zip(
                    subset["word"], x, y
                ):
                    relationship_pairs.append({
                        "family_id": family_id,
                        "model_condition": condition,
                        "layer": layer,
                        "outcome": outcome,
                        "word": word,
                        "representation_value": xv,
                        "outcome_value": yv
                    })

    frame = pd.DataFrame(rows)

    assert len(frame) == family["expected_tests"]

    valid = frame["p_value_raw"].notna()

    # Undefined tests remain in the multiplicity denominator.
    correction_input = frame["p_value_raw"].fillna(1.0)

    reject, adjusted, _, _ = multipletests(
        correction_input,
        alpha=ALPHA,
        method="fdr_bh"
    )

    frame["p_value_bh"] = np.where(
        valid, adjusted, np.nan
    )

    frame["significant_bh"] = reject & valid

    new_families[family_id] = {
        "tests": len(frame),
        "valid_tests": int(valid.sum()),
        "undefined_tests": int((~valid).sum()),
        "significant": int(
            frame["significant_bh"].sum()
        ),
        "positive_significant": int(
            (
                frame["significant_bh"] &
                (frame["spearman_rho"] > 0)
            ).sum()
        ),
        "negative_significant": int(
            (
                frame["significant_bh"] &
                (frame["spearman_rho"] < 0)
            ).sum()
        ),
        "correction": "fdr_bh"
    }

    relationship_rows.append(frame)

    print("\n", family_id, "RESULTS")

    print(frame[[
        "model_condition",
        "layer",
        "outcome",
        "paired_words",
        "spearman_rho",
        "ci95_low",
        "ci95_high",
        "p_value_raw",
        "p_value_bh",
        "significant_bh"
    ]].to_string(index=False))

    print(json.dumps(
        new_families[family_id], indent=2
    ))

relationships = pd.concat(
    relationship_rows, ignore_index=True
)

pairs = pd.DataFrame(relationship_pairs)

assert len(relationships) == 96
assert len(pairs) == 7360

save(
    "lora_representation_relationship_statistics.csv",
    relationships
)

save(
    "lora_representation_relationship_word_pairs.csv",
    pairs
)

print("F09: 64/64 tests completed")
print("F10: 32/32 tests completed")
print("STEP 153 COMPLETE")

# ============================================================
# STEP 154 — CONFOUNDING AND SENSITIVITY
# ============================================================

heading("STEP 154 — CONFOUNDING AND SENSITIVITY")

sensitivity_completed = {}

def sensitivity_save(name, frame):
    assert len(frame) > 0

    path = save(
        f"lora_sensitivity_{name}.csv",
        frame
    )

    sensitivity_completed[name] = {
        "records": len(frame),
        "path": str(path),
        "analysis_type": "descriptive"
    }

def partial_spearman(x, y, z):

    frame = pd.DataFrame({
        "x": x,
        "y": y,
        "z": z
    }).replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    n = len(frame)

    if n < 4:
        return n, np.nan, np.nan, "insufficient_pairs"

    if any(
        frame[c].nunique() < 2
        for c in ["x", "y", "z"]
    ):
        return n, np.nan, np.nan, "constant_variable"

    rx = rankdata(frame["x"])
    ry = rankdata(frame["y"])
    rz = rankdata(frame["z"])

    design = np.column_stack([
        np.ones(n), rz
    ])

    residual_x = rx - design @ np.linalg.lstsq(
        design, rx, rcond=None
    )[0]

    residual_y = ry - design @ np.linalg.lstsq(
        design, ry, rcond=None
    )[0]

    if (
        np.linalg.norm(residual_x) < 1e-10 or
        np.linalg.norm(residual_y) < 1e-10
    ):
        return n, spearman(rx, ry), np.nan, "constant_residual"

    return (
        n,
        correlation(rx, ry),
        correlation(residual_x, residual_y),
        "valid"
    )

baseline = sources["full_adapter_baseline"]

base_words = (
    baseline[baseline["model_condition"] == "BASE"]
    .groupby("word", as_index=False)
    .agg(
        baseline_mean_token_logprob=(
            "mean_token_log_prob", "mean"
        ),
        target_token_length=(
            "target_token_count", "mean"
        )
    )
)

assert len(base_words) == 50

discovery = data[
    data["word_group"] == "discovery"
].merge(
    base_words,
    on="word",
    validate="many_to_one"
)

assert len(discovery) == 200

# 1 and 2: Baseline probability and target length adjustment.

for name, covariate in [
    (
        "baseline_probability_adjustment",
        "baseline_mean_token_logprob"
    ),
    (
        "target_token_length_adjustment",
        "target_token_length"
    )
]:

    rows = []

    for condition in conditions:

        subset = discovery[
            discovery["model_condition"] == condition
        ]

        for layer in layers:

            representation = (
                f"neutral_last_target_token_layer_{layer}"
                "_delta_related_alignment"
            )

            outcomes = [
                "full_adapter_lexical_rate",
                "full_adapter_semantic_rate_preliminary",
                "prefix_logprob_gain_per_token",
                f"layer_{layer}_normalized_ablation"
            ]

            for outcome in outcomes:

                n, raw, adjusted, status = partial_spearman(
                    subset[representation],
                    subset[outcome],
                    subset[covariate]
                )

                rows.append({
                    "model_condition": condition,
                    "layer": layer,
                    "outcome": outcome,
                    "covariate": covariate,
                    "paired_words": n,
                    "unadjusted_spearman": raw,
                    "partial_spearman": adjusted,
                    "status": status
                })

    frame = pd.DataFrame(rows)

    assert len(frame) == 128

    sensitivity_save(name, frame)

# Prepare representation sensitivity data.

alignment = sources["semantic_alignment"]

alignment = alignment[
    alignment["model_condition"].isin(conditions) &
    alignment["layer"].isin(layers)
].copy()

assert len(alignment) == 11520

primary = alignment[
    (alignment["probe_family"] == "neutral") &
    (alignment["pooling"] == "last_target_token")
]

assert len(primary) == 2880

# 3: Discovery versus specificity.

group_summary = (
    primary.groupby(
        ["model_condition", "layer", "word_group"],
        as_index=False
    )
    .agg(
        words=("word", "nunique"),
        mean_alignment=("delta_related_alignment", "mean"),
        median_alignment=("delta_related_alignment", "median"),
        sd_alignment=("delta_related_alignment", "std")
    )
)

assert len(group_summary) == 64

sensitivity_save(
    "discovery_vs_specificity_comparison",
    group_summary
)

# 4 and 5: Paired probe and pooling comparisons.

def paired_representation_summary(
    frame, comparison_column, first, second
):

    pivot = frame.pivot(
        index=["model_condition", "layer", "word"],
        columns=comparison_column,
        values="delta_related_alignment"
    ).reset_index()

    pivot = pivot.dropna(subset=[first, second])

    pivot["paired_difference"] = (
        pivot[second] - pivot[first]
    )

    return (
        pivot.groupby(
            ["model_condition", "layer"],
            as_index=False
        )
        .agg(
            paired_words=("word", "nunique"),
            first_mean=(first, "mean"),
            second_mean=(second, "mean"),
            mean_paired_difference=(
                "paired_difference", "mean"
            )
        )
        .assign(
            first_variant=first,
            second_variant=second
        )
    )

probe_summary = paired_representation_summary(
    alignment[
        alignment["pooling"] == "last_target_token"
    ],
    "probe_family",
    "neutral",
    "contextual"
)

assert len(probe_summary) == 32

sensitivity_save(
    "neutral_vs_contextual_probes",
    probe_summary
)

pooling_summary = paired_representation_summary(
    alignment[
        alignment["probe_family"] == "neutral"
    ],
    "pooling",
    "last_target_token",
    "mean_target_tokens"
)

assert len(pooling_summary) == 32

sensitivity_save(
    "last_vs_mean_target_token_pooling",
    pooling_summary
)

# 6: Related expression versus assigned meaning.

meaning = primary.copy()

meaning["paired_difference"] = (
    meaning["delta_related_alignment"] -
    meaning["delta_meaning_alignment"]
)

meaning_summary = (
    meaning.groupby(
        ["model_condition", "layer"],
        as_index=False
    )
    .agg(
        words=("word", "nunique"),
        related_alignment=(
            "delta_related_alignment", "mean"
        ),
        assigned_meaning_alignment=(
            "delta_meaning_alignment", "mean"
        ),
        paired_difference=(
            "paired_difference", "mean"
        )
    )
)

assert len(meaning_summary) == 32

sensitivity_save(
    "related_expression_vs_assigned_meaning",
    meaning_summary
)

# 7 and 8: Token-length-matched controls.
# Use the frozen template-level alignment archive so that
# matched and original scores use identical word/template pairs.

import gzip

archive = (
    ROOT / "results/phase4/"
    "lora_semantic_alignment_scores.jsonl.gz"
)

original = (
    ROOT / "results/phase4/"
    "lora_semantic_alignment_scores.jsonl"
)

archive_manifest_path = (
    ROOT / "protocols/phase4/"
    "lora_phase4_archive_manifest.json"
)

archive_manifest = json.loads(
    archive_manifest_path.read_text()
)

if archive.exists():

    assert sha256(archive) == archive_manifest["archive_sha256"]

    with gzip.open(archive, "rb") as f:
        raw = f.read()

else:

    raw = original.read_bytes()

assert hashlib.sha256(raw).hexdigest() == (
    archive_manifest["original_sha256"]
)

template_rows = []

for line in raw.splitlines():

    row = json.loads(line)

    if (
        row["model_condition"] in conditions and
        row["layer"] in layers
    ):
        template_rows.append(row)

del raw

template_data = pd.DataFrame(template_rows)

for name, metric in [
    (
        "reference_token_length_matched_controls",
        "delta_reference_matched_alignment"
    ),
    (
        "invented_token_length_matched_controls",
        "delta_invented_matched_alignment"
    )
]:

    keys = [
        "model_condition",
        "layer",
        "probe_family",
        "pooling"
    ]

    rows = []

    for group, subset in template_data.groupby(keys):

        matched = subset.dropna(
            subset=[
                metric,
                "delta_related_alignment"
            ]
        ).copy()

        if len(matched):

            matched["difference"] = (
                matched[metric] -
                matched["delta_related_alignment"]
            )

            word_means = matched.groupby("word")[[
                metric,
                "delta_related_alignment",
                "difference"
            ]].mean()

            matched_mean = word_means[metric].mean()

            original_mean = word_means[
                "delta_related_alignment"
            ].mean()

            difference = word_means["difference"].mean()

        else:
            matched_mean = np.nan
            original_mean = np.nan
            difference = np.nan

        rows.append({
            **dict(zip(keys, group)),
            "eligible_words": subset["word"].nunique(),
            "matched_words": matched["word"].nunique(),
            "matched_templates": len(matched),
            "matched_mean": matched_mean,
            "original_mean_identical_templates": original_mean,
            "paired_difference": difference,
            "status": (
                "valid" if len(matched)
                else "no_matched_controls"
            )
        })

    frame = pd.DataFrame(rows)

    assert len(frame) == 128

    sensitivity_save(name, frame)

del template_data, template_rows

# Prepare semantic sensitivity data.

semantic = sources["semantic_generation"].copy()

semantic = semantic[
    semantic["model_condition"].isin(conditions)
].copy()

assert len(semantic) == 4320

semantic["label"] = (
    semantic["semantic_label"]
    .fillna("")
    .astype(str)
    .str.upper()
    .str.strip()
)

semantic["strict"] = (
    semantic["semantic_adopted"].astype(int)
)

semantic["lexical"] = semantic["adopted"].astype(int)

semantic["inclusive"] = (
    (semantic["lexical"] == 1) &
    semantic["label"].isin(["CORRECT", "AMBIGUOUS"])
).astype(int)

semantic["human"] = (
    semantic["semantic_annotation_source"] ==
    "existing_human_annotation"
).astype(int)

# 9: Strict versus ambiguity-inclusive adoption.

semantic_summary = (
    semantic.groupby(
        ["model_condition", "intervention"],
        as_index=False
    )
    .agg(
        responses=("word", "size"),
        lexical_adoptions=("lexical", "sum"),
        strict_adoptions=("strict", "sum"),
        inclusive_adoptions=("inclusive", "sum")
    )
)

semantic_summary["strict_rate"] = (
    semantic_summary["strict_adoptions"] /
    semantic_summary["responses"]
)

semantic_summary["inclusive_rate"] = (
    semantic_summary["inclusive_adoptions"] /
    semantic_summary["responses"]
)

for rate in ["strict_rate", "inclusive_rate"]:

    reference = (
        semantic_summary[
            semantic_summary["intervention"] == "full_adapter"
        ].set_index("model_condition")[rate]
    )

    semantic_summary[f"{rate}_reduction_pp"] = (
        semantic_summary["model_condition"].map(reference) -
        semantic_summary[rate]
    ) * 100

assert len(semantic_summary) == 24

sensitivity_save(
    "strict_vs_ambiguity_inclusive_semantic_adoption",
    semantic_summary
)

# 10: Human-annotated subset.
# Report precision among human-reviewed lexical adoptions.

human_rows = semantic[
    (semantic["human"] == 1) &
    (semantic["lexical"] == 1)
]

assert len(human_rows) == 148

human_summary = (
    human_rows.groupby(
        ["model_condition", "intervention"],
        as_index=False
    )
    .agg(
        reviewed_responses=("word", "size"),
        correct_responses=("strict", "sum"),
        inclusive_responses=("inclusive", "sum"),
        unique_review_ids=("review_id", "nunique"),
        unique_words=("word", "nunique")
    )
)

human_summary = semantic_summary[[
    "model_condition",
    "intervention",
    "lexical_adoptions"
]].merge(
    human_summary,
    on=["model_condition", "intervention"],
    how="left"
)

count_columns = [
    "reviewed_responses",
    "correct_responses",
    "inclusive_responses",
    "unique_review_ids",
    "unique_words"
]

human_summary[count_columns] = (
    human_summary[count_columns].fillna(0).astype(int)
)

human_summary["human_review_coverage"] = (
    human_summary["reviewed_responses"] /
    human_summary["lexical_adoptions"].replace(0, np.nan)
)

human_summary["human_semantic_precision"] = (
    human_summary["correct_responses"] /
    human_summary["reviewed_responses"].replace(0, np.nan)
)

human_summary["human_inclusive_precision"] = (
    human_summary["inclusive_responses"] /
    human_summary["reviewed_responses"].replace(0, np.nan)
)

sensitivity_save(
    "human_annotated_subset_descriptive_analysis",
    human_summary
)

# 11: Conditional semantic precision.

precision = semantic_summary.copy()

denominator = precision[
    "lexical_adoptions"
].replace(0, np.nan)

precision["strict_semantic_precision"] = (
    precision["strict_adoptions"] / denominator
)

precision["inclusive_semantic_precision"] = (
    precision["inclusive_adoptions"] / denominator
)

sensitivity_save(
    "conditional_semantic_precision",
    precision
)

# 12: Training exposure and optimization audit.

training_rows = []
exposure_rows = []
training_input_checksums = {}

for condition in conditions:

    config_path = (
        ROOT / "configs" /
        condition / "adapter_config.json"
    )

    train_path = (
        ROOT / "data/datasets/mlx_v2" /
        condition / "train.jsonl"
    )

    assert config_path.exists(), config_path
    assert train_path.exists(), train_path

    config = json.loads(config_path.read_text())

    training_records = [
        json.loads(line)
        for line in train_path.read_text().splitlines()
        if line.strip()
    ]

    training_input_checksums[str(config_path)] = (
        sha256(config_path)
    )

    training_input_checksums[str(train_path)] = (
        sha256(train_path)
    )

    iterations = config.get(
        "iters",
        config.get("iterations")
    )

    batch_size = config.get("batch_size")

    grad_accumulation = config.get(
        "grad_accumulation_steps",
        config.get("gradient_accumulation_steps", 1)
    )

    nominal_epochs = None

    if iterations is not None and batch_size is not None:
        nominal_epochs = (
            iterations * batch_size * grad_accumulation /
            len(training_records)
        )

    training_rows.append({
        "model_condition": condition,
        "training_examples": len(training_records),
        "iterations": iterations,
        "batch_size": batch_size,
        "gradient_accumulation_steps": grad_accumulation,
        "nominal_epochs": nominal_epochs,
        "learning_rate": config.get("learning_rate"),
        "seed": config.get("seed"),
        "num_layers": config.get("num_layers"),
        "config_path": str(config_path),
        "training_path": str(train_path),
        "config_sha256": sha256(config_path),
        "training_sha256": sha256(train_path),
        "config_json": json.dumps(config, sort_keys=True)
    })

    import re

    word_patterns = {
        word: re.compile(
            r"(?<!\w)" + re.escape(word) + r"(?!\w)",
            re.IGNORECASE
        )
        for word in sorted(data["word"].unique())
    }

    texts = [
        json.dumps(
            record, ensure_ascii=False, sort_keys=True
        )
        for record in training_records
    ]

    for word, pattern in word_patterns.items():

        matching = [
            text for text in texts
            if pattern.search(text)
        ]

        exposure_rows.append({
            "model_condition": condition,
            "word": word,
            "training_records_containing_word": len(matching),
            "distinct_matching_training_records": len(set(matching)),
            "total_surface_occurrences": sum(
                len(pattern.findall(text))
                for text in matching
            )
        })

training = pd.DataFrame(training_rows)
exposures = pd.DataFrame(exposure_rows)

assert len(training) == 4
assert len(exposures) == 360

sensitivity_save(
    "training_exposure_and_optimization_step_audit",
    training
)

save(
    "lora_training_word_exposure_audit.csv",
    exposures
)

print("\nTRAINING AUDIT")

print(training.drop(
    columns=["config_json"]
).to_string(index=False))

print("\nWORD EXPOSURE SUMMARY")

print(
    exposures.groupby("model_condition")[
        "training_records_containing_word"
    ].agg(["min", "mean", "median", "max"])
)

assert set(sensitivity_completed) == set(
    protocol["sensitivity_analyses"]
)

assert len(sensitivity_completed) == 12

print("\nSensitivity analyses: 12/12 executed")
print("STEP 154 COMPLETE")

# ============================================================
# STEP 155 — STATISTICAL CONSOLIDATION
# ============================================================

heading("STEP 155 — STATISTICAL CONSOLIDATION")

statistical_files = {
    "F01": "lora_factorial_statistics.csv",
    "F02": "lora_layer_statistics.csv",
    "F03": "lora_layer_21_vs_24_statistics.csv",
    "F04": "lora_projection_statistics.csv",
    "F05": "lora_specificity_statistics.csv",
    "F06": "lora_free_generation_statistics.csv",
    "F07": "lora_semantic_generation_statistics.csv",
    "F08": "lora_semantic_representation_statistics.csv"
}

all_families = {
    **previous_families,
    **new_families
}

consolidated = []

for family_id, filename in statistical_files.items():

    frame = pd.read_csv(OUT / filename)

    assert len(frame) == (
        families[family_id]["expected_tests"]
    )

    frame["family_id"] = family_id

    frame["correction"] = "holm"

    frame["adjusted_p_value"] = frame["p_value_holm"]

    frame["significant"] = frame["significant_holm"]

    assert int(frame["significant"].sum()) == (
        all_families[family_id]["significant"]
    )

    frame["test_status"] = np.where(
        frame["p_value_raw"].notna(),
        "valid",
        "undefined"
    )

    consolidated.append(frame)

exploratory = relationships.copy()

exploratory["correction"] = "fdr_bh"

exploratory["adjusted_p_value"] = (
    exploratory["p_value_bh"]
)

exploratory["significant"] = (
    exploratory["significant_bh"]
)

exploratory["test_status"] = exploratory["status"]

consolidated.append(exploratory)

master = pd.concat(
    consolidated,
    ignore_index=True,
    sort=False
)

assert len(master) == 303

master.insert(
    0,
    "statistical_test_id",
    [
        f"{family_id}_{i + 1:03d}"
        for family_id, group in master.groupby(
            "family_id", sort=False
        )
        for i in range(len(group))
    ]
)

assert master["statistical_test_id"].is_unique

summary_rows = []

for family_id in sorted(families):

    subset = master[
        master["family_id"] == family_id
    ]

    planned = families[family_id]["expected_tests"]

    assert len(subset) == planned

    valid = subset["p_value_raw"].notna()

    significant = int(
        subset["significant"].sum()
    )

    summary_rows.append({
        "family_id": family_id,
        "family_name": families[family_id]["name"],
        "planned_tests": planned,
        "completed_tests": len(subset),
        "valid_tests": int(valid.sum()),
        "undefined_tests": int((~valid).sum()),
        "significant_tests": significant,
        "non_significant_valid_tests": (
            int(valid.sum()) - significant
        ),
        "correction": families[family_id]["correction"]
    })

summary = pd.DataFrame(summary_rows)

assert len(summary) == 10
assert summary["planned_tests"].sum() == 303
assert summary["completed_tests"].sum() == 303

assert (
    summary["significant_tests"] +
    summary["non_significant_valid_tests"] +
    summary["undefined_tests"]
).sum() == 303

save(
    "lora_phase5_all_statistical_tests.csv",
    master
)

save(
    "lora_phase5_statistical_family_summary.csv",
    summary
)

# Verify previous outputs remain unchanged.

for path, expected in previous_checksums.items():
    assert sha256(path) == expected, path

for path, expected in checksums.items():
    assert sha256(path) == expected, path

for path, expected in training_input_checksums.items():
    assert sha256(path) == expected, path

for name, source in protocol["source_audit"].items():
    assert sha256(source["path"]) == source["sha256"], name

assert sha256(protocol_path) == protocol_hash

manifest = {
    "phase": "5.1B",
    "steps": [153, 154, 155],
    "protocol_sha256": protocol_hash,
    "statistical_families": 10,
    "planned_tests": 303,
    "completed_tests": 303,
    "valid_tests": int(summary["valid_tests"].sum()),
    "undefined_tests": int(summary["undefined_tests"].sum()),
    "significant_tests": int(summary["significant_tests"].sum()),
    "non_significant_valid_tests": int(
        summary["non_significant_valid_tests"].sum()
    ),
    "primary_holm_tests": 207,
    "exploratory_bh_tests": 96,
    "bootstrap_resamples": B,
    "permutation_resamples": P,
    "random_seed": SEED,
    "aggregation_unit": "word",
    "families": all_families,
    "sensitivity_analyses": sensitivity_completed,
    "sensitivity_analyses_executed": 12,
    "semantic_annotation_status": "mixed_human_preliminary",
    "training_exposure_counting_method": (
        "case_insensitive_whole_word_matching_in_training_records"
    ),
    "training_input_checksums": training_input_checksums,
    "previous_output_checksums": previous_checksums,
    "new_output_checksums": checksums,
    "source_checksums": {
        name: source["sha256"]
        for name, source in protocol["source_audit"].items()
    },
    "script_sha256": sha256(Path(__file__)),
    "new_training_performed": False,
    "new_model_inference_performed": False,
    "status": "statistical_analyses_executed"
}

manifest_path = (
    PROTOCOL / "lora_phase5_statistical_manifest.json"
)

manifest_path.write_text(
    json.dumps(manifest, indent=2) + "\n"
)

manifest_checksum_path = (
    PROTOCOL / "lora_phase5_statistical_manifest.sha256"
)

manifest_checksum_path.write_text(
    sha256(manifest_path) + "\n"
)

heading("FINAL STATISTICAL FAMILY SUMMARY")

print(summary.to_string(index=False))

heading("FINAL VALIDATION")

print("Frozen protocol checksum: PASSED")
print("Source checksums: 12/12 PASSED")
print("Previous statistical outputs: VERIFIED")
print("Previous statistical tests: 207/207")
print("F09 representation-behavior tests: 64/64")
print("F10 representation-ablation tests: 32/32")
print("Sensitivity analyses executed: 12/12")
print("Statistical families: 10/10")
print("Total statistical tests: 303/303")
print("Valid tests:", manifest["valid_tests"])
print("Undefined tests:", manifest["undefined_tests"])
print("Significant tests:", manifest["significant_tests"])
print(
    "Non-significant valid tests:",
    manifest["non_significant_valid_tests"]
)
print("Primary Holm tests: 207")
print("Exploratory BH tests: 96")
print("Output checksums: PASSED")
print("Statistical manifest:", manifest_path)
print("Manifest checksum:", sha256(manifest_path))
print("New training performed: False")
print("New model inference performed: False")
print("STEP 155 COMPLETE")
print("MASTER STATISTICAL EXECUTION COMPLETE")

