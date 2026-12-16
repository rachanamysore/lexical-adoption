from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path("experiments/lora")
DATA = ROOT / "results/phase5"
PROTOCOL = ROOT / "protocols/phase5"
OUT = ROOT / "figures/phase5"

OUT.mkdir(parents=True, exist_ok=True)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

manifest_path = (
    PROTOCOL / "lora_phase5_statistical_manifest.json"
)

manifest = json.loads(manifest_path.read_text())

assert sha256(manifest_path) == (
    PROTOCOL / "lora_phase5_statistical_manifest.sha256"
).read_text().split()[0]

verified = 0

for key in [
    "previous_output_checksums",
    "new_output_checksums"
]:
    for path, expected in manifest[key].items():
        assert sha256(path) == expected, path
        verified += 1

print("Verified statistical files:", verified)

CONDITIONS = [
    "low_freq_low_div",
    "low_freq_high_div",
    "high_freq_low_div",
    "high_freq_high_div"
]

SHORT = {
    CONDITIONS[0]: "LL",
    CONDITIONS[1]: "LH",
    CONDITIONS[2]: "HL",
    CONDITIONS[3]: "HH"
}

COLORS = {
    CONDITIONS[0]: "#4477AA",
    CONDITIONS[1]: "#66CCEE",
    CONDITIONS[2]: "#228833",
    CONDITIONS[3]: "#CC6677"
}

INTERVENTIONS = [
    "full_adapter",
    "layer_21_disabled",
    "layer_24_disabled",
    "global_up_disabled",
    "global_gate_disabled",
    "all_adapters_disabled"
]

INTERVENTION_LABELS = [
    "Full",
    "L21 off",
    "L24 off",
    "Up off",
    "Gate off",
    "All off"
]

PROJECTIONS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj"
]

LAYERS = list(range(20, 28))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "axes.unicode_minus": True
})

saved = []
sources = {}

def read(filename):
    path = DATA / filename
    assert path.exists(), path
    sources[str(path)] = sha256(path)
    return pd.read_csv(path)

def save(fig, name):
    for ext in ["pdf", "svg", "png"]:
        path = OUT / f"{name}.{ext}"
        fig.savefig(path, facecolor="white")
        assert path.stat().st_size > 0
        saved.append({
            "path": str(path),
            "sha256": sha256(path),
            "size_bytes": path.stat().st_size
        })

    plt.close(fig)
    print("Saved:", name)

def ordered(df, column, values):
    assert not df[column].duplicated().any(), column
    assert set(df[column]) == set(values), column
    return df.set_index(column).loc[values].reset_index()

def significance(value):
    if pd.isna(value):
        return ""
    if isinstance(value, str):
        return "*" if value.lower() == "true" else ""
    return "*" if bool(value) else ""

def errors(df, mean, low, high):
    y = df[mean].to_numpy(float)
    lower = y - df[low].to_numpy(float)
    upper = df[high].to_numpy(float) - y

    assert np.isfinite(y).all()
    assert (lower >= -1e-10).all()
    assert (upper >= -1e-10).all()

    return np.vstack([
        np.maximum(lower, 0),
        np.maximum(upper, 0)
    ])

def condition_legend(ax, **kwargs):
    ax.legend(
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        **kwargs
    )

def grouped_bars(
    ax, df, category, categories,
    metric, labels, low=None,
    high=None, sig=None
):
    x = np.arange(len(categories))
    width = 0.19

    for i, condition in enumerate(CONDITIONS):
        sub = ordered(
            df[df.model_condition == condition],
            category,
            categories
        )

        positions = x + (i - 1.5) * width
        y = sub[metric].to_numpy(float)

        err = None
        if low is not None:
            err = errors(sub, metric, low, high)

        ax.bar(
            positions,
            y,
            width,
            color=COLORS[condition],
            label=SHORT[condition],
            yerr=err,
            capsize=2,
            error_kw={"linewidth": 0.8}
        )

        if sig is not None:
            for j, position in enumerate(positions):
                if significance(sub.iloc[j][sig]):
                    top = (
                        sub.iloc[j][high]
                        if high is not None
                        else y[j]
                    )

                    ax.annotate(
                        "*",
                        (position, top),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        fontsize=9
                    )

    ax.set_xticks(x, labels)
    ax.axhline(0, color="0.4", linewidth=0.7)
    ax.margins(y=0.15)


# =====================================================
# FIGURE 1 — FREQUENCY AND DIVERSITY
# =====================================================

factorial = read(
    "lora_factorial_condition_summary.csv"
)

factorial_stats = read(
    "lora_factorial_statistics.csv"
)

factorial = ordered(
    factorial,
    "model_condition",
    CONDITIONS
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4),
    constrained_layout=True
)

ax = axes[0]

bars = ax.bar(
    [SHORT[c] for c in CONDITIONS],
    factorial.adoption_pct,
    color=[COLORS[c] for c in CONDITIONS]
)

ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=3,
    fontsize=9
)

ax.set_ylim(0, 100)
ax.set_ylabel("Lexical adoption (%)")
ax.set_title("A. Adoption across exposure conditions")

ax = axes[1]

contrast_order = [
    "frequency_main_effect",
    "diversity_main_effect",
    "interaction"
]

# Preserve the exact interaction identifier in the source.
interaction = factorial_stats[
    ~factorial_stats.contrast.isin(
        contrast_order[:2]
    )
].contrast.tolist()

assert len(interaction) == 1
contrast_order[2] = interaction[0]

sub = ordered(
    factorial_stats,
    "contrast",
    contrast_order
)

y = np.arange(3)

ax.errorbar(
    sub.effect_percentage_points,
    y,
    xerr=errors(
        sub,
        "effect_percentage_points",
        "ci95_low_percentage_points",
        "ci95_high_percentage_points"
    ),
    fmt="o",
    color="#4477AA",
    capsize=4
)

ax.set_yticks(
    y,
    ["Frequency", "Diversity", "Interaction"]
)

ax.invert_yaxis()
ax.axvline(0, color="0.5", linestyle="--")
ax.set_xlabel("Effect (percentage points)")
ax.set_title("B. Paired factorial contrasts")

for i, row in sub.iterrows():
    ax.annotate(
        significance(row.significant_holm),
        (row.ci95_high_percentage_points, i),
        xytext=(5, 0),
        textcoords="offset points"
    )

save(fig, "figure_01_factorial_effects")


# =====================================================
# FIGURE 2 — LAYER-WISE ABLATION
# =====================================================

layer = read("lora_layer_statistics.csv")

fig, ax = plt.subplots(
    figsize=(8, 4.5),
    constrained_layout=True
)

for condition in CONDITIONS:
    sub = ordered(
        layer[layer.model_condition == condition],
        "ablated_layer",
        LAYERS
    )

    ax.plot(
        sub.ablated_layer,
        sub.mean_effect,
        marker="o",
        color=COLORS[condition],
        label=SHORT[condition]
    )

    ax.fill_between(
        sub.ablated_layer,
        sub.ci95_low,
        sub.ci95_high,
        color=COLORS[condition],
        alpha=0.12
    )

ax.axvline(
    21,
    linestyle="--",
    color="0.5",
    linewidth=0.8
)

ax.set_xticks(LAYERS)
ax.set_xlabel("Ablated transformer layer")
ax.set_ylabel("Log-probability reduction per token")
ax.set_title("Layer-wise adapter ablation")
ax.legend(ncol=4)

save(fig, "figure_02_layer_ablation")


# =====================================================
# FIGURE 3 — LAYER 21 VERSUS LAYER 24
# =====================================================

comparison = read(
    "lora_layer_21_vs_24_statistics.csv"
)

comparison = ordered(
    comparison,
    "model_condition",
    CONDITIONS
)

fig, ax = plt.subplots(
    figsize=(6.5, 4),
    constrained_layout=True
)

for i, row in comparison.iterrows():
    ax.errorbar(
        row.mean_effect,
        i,
        xerr=[[
            row.mean_effect - row.ci95_low
        ], [
            row.ci95_high - row.mean_effect
        ]],
        fmt="o",
        color=COLORS[row.model_condition],
        capsize=4
    )

    ax.annotate(
        significance(row.significant_holm),
        (row.ci95_high, i),
        xytext=(5, 0),
        textcoords="offset points"
    )

ax.set_yticks(
    range(4),
    [SHORT[c] for c in CONDITIONS]
)

ax.invert_yaxis()
ax.axvline(0, color="0.5", linestyle="--")
ax.set_xlabel("Layer 21 minus Layer 24 ablation effect")
ax.set_title("Paired layer comparison")

save(fig, "figure_03_layer21_vs_layer24")


# =====================================================
# FIGURE 4 — PROJECTION ABLATION
# =====================================================

projection = read(
    "lora_projection_statistics.csv"
)

fig, axes = plt.subplots(
    2, 1,
    figsize=(10, 8),
    constrained_layout=True
)

for ax, scope, title in zip(
    axes,
    ["all_adapted_layers", "layer_21"],
    [
        "A. Projection ablation across adapted layers",
        "B. Projection ablation within Layer 21"
    ]
):
    grouped_bars(
        ax,
        projection[projection.scope == scope],
        "projection",
        PROJECTIONS,
        "mean_effect",
        ["Q", "K", "V", "O", "Gate", "Up", "Down"],
        "ci95_low",
        "ci95_high",
        "significant_holm"
    )

    ax.set_title(title)
    ax.set_ylabel("Log-probability reduction per token")
    ax.legend(ncol=4)

save(fig, "figure_04_projection_ablation")


# =====================================================
# FIGURE 5 — LEXICAL SPECIFICITY
# =====================================================

specificity = read(
    "lora_specificity_statistics.csv"
)

fig, axes = plt.subplots(
    2, 1,
    figsize=(10, 8),
    constrained_layout=True
)

for ax, outcome, title in zip(
    axes,
    [
        "lexical_specificity",
        "invented_vs_english_specificity"
    ],
    [
        "A. Correct versus unrelated invented word",
        "B. Correct invented word versus English meaning"
    ]
):
    grouped_bars(
        ax,
        specificity[specificity.outcome == outcome],
        "intervention",
        INTERVENTIONS[1:],
        "mean_effect",
        INTERVENTION_LABELS[1:],
        "ci95_low",
        "ci95_high",
        "significant_holm"
    )

    ax.set_ylabel("Difference in ablation effects")
    ax.set_title(title)
    ax.legend(ncol=4)

save(fig, "figure_05_lexical_specificity")


# =====================================================
# FIGURE 6 — FREE GENERATION
# =====================================================

generation = read(
    "lora_free_generation_statistics.csv"
)

semantic_summary = read(
    "lora_semantic_generation_condition_summary.csv"
)

fig, axes = plt.subplots(
    2, 1,
    figsize=(10, 8),
    constrained_layout=True
)

grouped_bars(
    axes[0],
    semantic_summary,
    "intervention",
    INTERVENTIONS,
    "lexical_adoption_pct",
    INTERVENTION_LABELS
)

axes[0].set_ylim(0, 100)
axes[0].set_ylabel("Lexical adoption (%)")
axes[0].set_title("A. Free-generation adoption")
axes[0].legend(ncol=4)

grouped_bars(
    axes[1],
    generation,
    "intervention",
    INTERVENTIONS[1:],
    "effect_percentage_points",
    INTERVENTION_LABELS[1:],
    "ci95_low_percentage_points",
    "ci95_high_percentage_points",
    "significant_holm"
)

axes[1].set_ylabel("Adoption reduction (pp)")
axes[1].set_title("B. Paired intervention effects")
axes[1].legend(ncol=4)

save(fig, "figure_06_free_generation")


# =====================================================
# FIGURE 7 — SEMANTIC ADOPTION AND PRECISION
# =====================================================

semantic_stats = read(
    "lora_semantic_generation_statistics.csv"
)

fig, axes = plt.subplots(
    3, 1,
    figsize=(10, 11),
    constrained_layout=True
)

grouped_bars(
    axes[0],
    semantic_summary,
    "intervention",
    INTERVENTIONS,
    "semantic_adoption_pct_preliminary",
    INTERVENTION_LABELS
)

axes[0].set_ylim(0, 100)
axes[0].set_ylabel("Correct adoption (%)")
axes[0].set_title("A. Strict semantic adoption")
axes[0].legend(ncol=4)

grouped_bars(
    axes[1],
    semantic_stats,
    "intervention",
    INTERVENTIONS[1:],
    "effect_percentage_points",
    INTERVENTION_LABELS[1:],
    "ci95_low_percentage_points",
    "ci95_high_percentage_points",
    "significant_holm"
)

axes[1].set_ylabel("Correct-adoption reduction (pp)")
axes[1].set_title("B. Paired semantic adoption effects")
axes[1].legend(ncol=4)

ax = axes[2]

for i, condition in enumerate(CONDITIONS):
    sub = ordered(
        semantic_summary[
            semantic_summary.model_condition == condition
        ],
        "intervention",
        INTERVENTIONS
    )

    positions = (
        np.arange(len(INTERVENTIONS))
        + (i - 1.5) * 0.19
    )

    valid = sub[
        "semantic_precision_pct_preliminary"
    ].notna().to_numpy()

    ax.scatter(
        positions[valid],
        sub.semantic_precision_pct_preliminary[valid],
        color=COLORS[condition],
        label=SHORT[condition],
        s=30
    )

    for j in np.flatnonzero(valid):
        ax.annotate(
            f"n={int(sub.iloc[j].lexical_adoptions)}",
            (
                positions[j],
                sub.iloc[j].semantic_precision_pct_preliminary
            ),
            xytext=(0, 5),
            textcoords="offset points",
            fontsize=6,
            rotation=90,
            ha="center"
        )

ax.set_xticks(
    range(len(INTERVENTIONS)),
    INTERVENTION_LABELS
)

ax.set_ylim(0, 125)
ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("Conditional precision (%)")
ax.set_title("C. Precision among lexical adoptions")
ax.legend(ncol=4)

fig.suptitle(
    "Semantic outcomes — preliminary mixed annotations",
    fontsize=12
)

save(fig, "figure_07_semantic_adoption")


# =====================================================
# FIGURE 8 — SEMANTIC REPRESENTATION
# =====================================================

representation = read(
    "lora_semantic_representation_statistics.csv"
)

fig, ax = plt.subplots(
    figsize=(9, 5),
    constrained_layout=True
)

for condition in CONDITIONS:
    sub = ordered(
        representation[
            representation.model_condition == condition
        ],
        "layer",
        LAYERS
    )

    ax.plot(
        sub.layer,
        sub.mean_effect_x1000,
        marker="o",
        color=COLORS[condition],
        label=SHORT[condition]
    )

    ax.fill_between(
        sub.layer,
        sub.ci95_low_x1000,
        sub.ci95_high_x1000,
        color=COLORS[condition],
        alpha=0.12
    )

ax.axhline(
    0,
    color="0.5",
    linestyle="--"
)

ax.set_xticks(LAYERS)
ax.set_xlabel("Transformer layer")
ax.set_ylabel("Change in relative alignment (×10⁻³)")
ax.set_title(
    "Semantic representation alignment\n"
    "Neutral probes, last target token"
)

ax.legend(ncol=4)

save(fig, "figure_08_semantic_alignment")


# =====================================================
# FIGURES 9–10 — REPRESENTATION RELATIONSHIPS
# =====================================================

relationships = read(
    "lora_representation_relationship_statistics.csv"
)

def heatmap(ax, df, title):
    matrix = df.pivot(
        index="model_condition",
        columns="layer",
        values="spearman_rho"
    ).loc[CONDITIONS, LAYERS]

    sig = df.pivot(
        index="model_condition",
        columns="layer",
        values="significant_bh"
    ).loc[CONDITIONS, LAYERS]

    image = ax.imshow(
        matrix,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(
        range(8),
        LAYERS
    )

    ax.set_yticks(
        range(4),
        [SHORT[c] for c in CONDITIONS]
    )

    for i in range(4):
        for j in range(8):
            value = matrix.iloc[i, j]

            label = (
                f"{value:.2f}"
                + significance(sig.iloc[i, j])
            )

            ax.text(
                j, i,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color=(
                    "white"
                    if abs(value) > 0.6
                    else "black"
                )
            )

    ax.set_title(title)
    ax.set_xlabel("Transformer layer")
    return image

fig, axes = plt.subplots(
    2, 1,
    figsize=(9, 6),
    constrained_layout=True
)

f09 = relationships[
    relationships.family_id == "F09"
]

for ax, outcome, title in zip(
    axes,
    [
        "full_adapter_lexical_rate",
        "full_adapter_semantic_rate_preliminary"
    ],
    [
        "A. Alignment versus lexical adoption",
        "B. Alignment versus preliminary semantic adoption"
    ]
):
    image = heatmap(
        ax,
        f09[f09.outcome == outcome],
        title
    )

fig.colorbar(
    image,
    ax=axes,
    label="Spearman ρ",
    shrink=0.8
)

save(fig, "figure_09_representation_behavior")


fig, ax = plt.subplots(
    figsize=(9, 3.8),
    constrained_layout=True
)

image = heatmap(
    ax,
    relationships[
        relationships.family_id == "F10"
    ],
    "Semantic alignment versus same-layer ablation"
)

fig.colorbar(
    image,
    ax=ax,
    label="Spearman ρ"
)

save(fig, "figure_10_representation_ablation")


# =====================================================
# SUPPLEMENTARY 1 — STATISTICAL FAMILY SUMMARY
# =====================================================

families = read(
    "lora_phase5_statistical_family_summary.csv"
)

fig, ax = plt.subplots(
    figsize=(9, 5),
    constrained_layout=True
)

y = np.arange(len(families))

ax.barh(
    y,
    families.significant_tests,
    color="#228833",
    label="Significant"
)

ax.barh(
    y,
    families.non_significant_valid_tests,
    left=families.significant_tests,
    color="#BBBBBB",
    label="Non-significant"
)

ax.set_yticks(
    y,
    families.family_id
)

ax.invert_yaxis()
ax.set_xlabel("Number of statistical tests")
ax.set_title("Corrected results across statistical families")
ax.legend()

save(fig, "supplementary_01_statistical_summary")


# =====================================================
# SUPPLEMENTARY 2 — REPRESENTATION SENSITIVITY
# =====================================================

sensitivity_specs = [
    (
        "neutral_vs_contextual_probes",
        "Neutral",
        "Contextual",
        "Probe family"
    ),
    (
        "last_vs_mean_target_token_pooling",
        "Last token",
        "Mean tokens",
        "Token pooling"
    )
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(10, 7),
    constrained_layout=True
)

for row, spec in enumerate(sensitivity_specs):
    filename, first, second, title = spec

    df = read(
        f"lora_sensitivity_{filename}.csv"
    )

    for col, (metric, label) in enumerate([
        ("first_mean", first),
        ("second_mean", second)
    ]):
        ax = axes[row, col]

        for condition in CONDITIONS:
            sub = ordered(
                df[df.model_condition == condition],
                "layer",
                LAYERS
            )

            ax.plot(
                sub.layer,
                sub[metric] * 1000,
                marker="o",
                color=COLORS[condition],
                label=SHORT[condition]
            )

        ax.axhline(
            0,
            color="0.5",
            linestyle="--"
        )

        ax.set_xticks(LAYERS)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Alignment change (×10⁻³)")
        ax.set_title(f"{title}: {label}")
        ax.legend(ncol=4)

save(fig, "supplementary_02_probe_sensitivity")


# =====================================================
# SUPPLEMENTARY 3 — CORRELATION ADJUSTMENTS
# =====================================================

baseline_adjustment = read(
    "lora_sensitivity_baseline_probability_adjustment.csv"
)

length_adjustment = read(
    "lora_sensitivity_target_token_length_adjustment.csv"
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4.5),
    constrained_layout=True
)

for ax, outcome, title in zip(
    axes,
    [
        "prefix_logprob_gain_per_token",
        "layer_21_normalized_ablation"
    ],
    [
        "A. Alignment versus probability gain",
        "B. Alignment versus Layer 21 ablation"
    ]
):
    base = ordered(
        baseline_adjustment[
            (baseline_adjustment.layer == 21)
            & (baseline_adjustment.outcome == outcome)
        ],
        "model_condition",
        CONDITIONS
    )

    length = ordered(
        length_adjustment[
            (length_adjustment.layer == 21)
            & (length_adjustment.outcome == outcome)
        ],
        "model_condition",
        CONDITIONS
    )

    assert np.allclose(
        base.unadjusted_spearman,
        length.unadjusted_spearman
    )

    x = np.arange(4)

    for offset, values, label, color in [
        (
            -0.25,
            base.unadjusted_spearman,
            "Unadjusted",
            "#4477AA"
        ),
        (
            0,
            base.partial_spearman,
            "Baseline adjusted",
            "#228833"
        ),
        (
            0.25,
            length.partial_spearman,
            "Length adjusted",
            "#CC6677"
        )
    ]:
        ax.bar(
            x + offset,
            values,
            width=0.24,
            label=label,
            color=color
        )

    ax.axhline(0, color="0.5")
    ax.set_xticks(x, [SHORT[c] for c in CONDITIONS])
    ax.set_ylabel("Spearman / partial Spearman ρ")
    ax.set_title(title)
    ax.legend()

save(fig, "supplementary_03_correlation_adjustments")


# =====================================================
# SUPPLEMENTARY 4 — TRAINING EXPOSURE
# =====================================================

training = read(
    "lora_sensitivity_training_exposure_and_optimization_step_audit.csv"
)

training = ordered(
    training,
    "model_condition",
    CONDITIONS
)

fig, axes = plt.subplots(
    1, 3,
    figsize=(11, 4),
    constrained_layout=True
)

for ax, metric, title in zip(
    axes,
    [
        "training_examples",
        "iterations",
        "nominal_epochs"
    ],
    [
        "A. Training examples",
        "B. Optimization steps",
        "C. Nominal epochs"
    ]
):
    bars = ax.bar(
        [SHORT[c] for c in CONDITIONS],
        training[metric],
        color=[COLORS[c] for c in CONDITIONS]
    )

    ax.bar_label(
        bars,
        fmt=(
            "%.2f"
            if metric == "nominal_epochs"
            else "%.0f"
        ),
        padding=3,
        fontsize=8
    )

    ax.set_title(title)
    ax.margins(y=0.15)

save(fig, "supplementary_04_training_exposure")


# =====================================================
# FINAL FIGURE AUDIT
# =====================================================

assert len(saved) == 42

for item in saved:
    path = Path(item["path"])

    assert path.exists()
    assert sha256(path) == item["sha256"]

for path, expected in sources.items():
    assert sha256(path) == expected

audit = {
    "step": 157,
    "phase": "5.2B",
    "main_figures": 10,
    "supplementary_figures": 4,
    "total_figures": 14,
    "export_formats": ["pdf", "svg", "png"],
    "png_dpi": 600,
    "total_exported_files": len(saved),
    "verified_statistical_files": verified,
    "statistical_manifest_sha256": sha256(
        manifest_path
    ),
    "figure_source_checksums": sources,
    "figure_files": saved,
    "condition_labels": SHORT,
    "condition_colors": COLORS,
    "semantic_label_status": "mixed_human_preliminary",
    "new_training_performed": False,
    "new_model_inference_performed": False,
    "new_statistical_tests_performed": False,
    "status": "publication_figures_generated"
}

audit_path = (
    PROTOCOL / "lora_phase5_figure_generation_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

print("\n" + "=" * 70)
print("FINAL FIGURE GENERATION AUDIT")
print("=" * 70)

print("Main figures: 10")
print("Supplementary figures: 4")
print("Total figures: 14")
print("Exported files:", len(saved))
print("Export formats: PDF, SVG, PNG")
print("PNG resolution: 600 DPI")
print("Statistical source checksums: PASSED")
print("Figure output checksums: PASSED")
print("New training performed: False")
print("New model inference performed: False")
print("New statistical tests performed: False")
print("Figure directory:", OUT)
print("Audit:", audit_path)
print("\nSTEP 157 COMPLETE")
