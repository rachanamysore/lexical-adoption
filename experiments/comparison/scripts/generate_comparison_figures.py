from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import csv
import subprocess
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

START = time.time()

ROOT = Path.home() / "lexical-adoption-comparison"
REPO = Path.home() / "lexical-adoption"
RESULTS = ROOT / "results"
PROTOCOLS = ROOT / "protocols"
FIGURES = ROOT / "figures"
TABLES = RESULTS / "publication_tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

COMMIT = "9ad3cac02f4270890b4fba1d1811710a0b5fa605"

CONDITIONS = [
    "low_freq_low_div",
    "low_freq_high_div",
    "high_freq_low_div",
    "high_freq_high_div"
]

SHORT = ["LL", "LH", "HL", "HH"]

METHODS = ["ICL", "LoRA"]

COLORS = {
    "ICL": "#4477AA",
    "LoRA": "#CC6677",
    "BASE": "#999999"
}

CONDITION_COLORS = [
    "#4477AA",
    "#66CCEE",
    "#228833",
    "#CC6677"
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none"
})

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

def write_csv(path, rows):
    assert rows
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

def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(REPO), *args]
    )

def pct(n, d):
    return 100 * n / d if d else np.nan

def panel(ax, label):
    ax.text(
        -0.12, 1.06, label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="bottom"
    )

def grid(ax):
    ax.grid(
        axis="y",
        color="#DDDDDD",
        linewidth=0.6,
        alpha=0.8
    )

def clean_percent(ax):
    ax.set_ylim(0, 108)
    ax.set_yticks(np.arange(0, 101, 20))
    grid(ax)

def label_bars(ax, bars, decimals=1):
    for bar in bars:
        h = bar.get_height()
        if np.isfinite(h):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.{decimals}f}",
                ha="center",
                va="bottom",
                fontsize=8
            )

print("=" * 80)
print("STEP 173 — PUBLICATION FIGURES AND TABLES")
print("=" * 80)

# ==========================================================
# 1. VERIFY ALL UPSTREAM SOURCES
# ==========================================================

audit_names = [
    "matched_semantic_merge_audit.json",
    "matched_behavioral_statistics_audit.json",
    "matched_semantic_statistics_audit.json",
    "matched_mechanistic_synthesis_audit.json"
]

source_checksums = {}
audit_checksums = {}

for name in audit_names:

    path = PROTOCOLS / name
    audit = json.loads(path.read_text())

    audit_checksums[name] = sha256(path)

    for relative, expected in audit["output_checksums"].items():

        source = ROOT / relative

        if not source.exists():
            source = RESULTS / relative

        assert source.exists(), str(source)
        assert sha256(source) == expected, str(source)

        source_checksums[
            str(source.relative_to(ROOT))
        ] = expected

mechanistic_audit = json.loads(
    (PROTOCOLS / audit_names[-1]).read_text()
)

assert mechanistic_audit["status"] == (
    "matched_mechanistic_synthesis_complete"
)

assert mechanistic_audit["source_tables"] == 49
assert mechanistic_audit["layer_profile_records"] == 88

for path, expected in (
    mechanistic_audit["source_checksums"].items()
):
    data = git("show", f"{COMMIT}:{path}")
    assert hashlib.sha256(data).hexdigest() == expected

repo_status_before = git("status", "--porcelain")
head_before = git("rev-parse", "HEAD")

print("Verified local result sources:", len(source_checksums))
print("Verified frozen Git source tables: 49")

# ==========================================================
# 2. LOAD AND VALIDATE COMPARATIVE DATA
# ==========================================================

semantic = read_jsonl(
    RESULTS / "matched_semantic_scores.jsonl"
)

behavior_stats = read_csv(
    RESULTS / "matched_behavioral_statistics.csv"
)

semantic_stats = read_csv(
    RESULTS / "matched_semantic_statistics.csv"
)

precision = read_csv(
    RESULTS / "matched_semantic_conditional_precision.csv"
)

profiles = read_csv(
    RESULTS / "matched_mechanistic_normalized_layer_profiles.csv"
)

provenance = read_csv(
    RESULTS / "matched_semantic_annotation_provenance.csv"
)

bounds = read_csv(
    RESULTS / "matched_semantic_provenance_bounds.csv"
)

sensitivity = read_csv(
    RESULTS / "matched_semantic_ambiguity_sensitivity.csv"
)

icl_findings = read_csv(
    RESULTS / "matched_mechanistic_icl_key_findings.csv"
)

lora_families = read_csv(
    RESULTS / "matched_mechanistic_lora_family_findings.csv"
)

inventory = read_csv(
    RESULTS / "matched_mechanistic_source_inventory.csv"
)

assert len(semantic) == 1620
assert len(behavior_stats) == 39
assert len(semantic_stats) == 84
assert len(precision) == 30
assert len(profiles) == 88
assert len(provenance) == 60
assert len(bounds) == 30
assert len(sensitivity) == 42
assert len(icl_findings) == 17
assert len(lora_families) == 10
assert len(inventory) == 49

assert sum(r["adopted"] for r in semantic) == 803
assert sum(r["semantic_adopted"] for r in semantic) == 581
assert sum(
    r["semantic_adopted_inclusive"] for r in semantic
) == 715

def select(method, condition=None, context=None):

    return [
        r for r in semantic
        if r["method"] == method
        and (
            condition is None
            or r["model_condition"] == condition
        )
        and (
            context is None
            or r["context"] == context
        )
    ]

def rate(method, condition, field, context=None):

    records = select(method, condition, context)

    assert records

    return pct(
        sum(r[field] for r in records),
        len(records)
    )

def icl_value(measurement, scope=None):

    matches = [
        r for r in icl_findings
        if r["measurement"] == measurement
        and (
            scope is None
            or r["analysis_scope"] == scope
        )
    ]

    assert len(matches) == 1, (
        measurement, scope
    )

    return float(matches[0]["value"])

def frozen_table(filename):

    matches = [
        r for r in inventory
        if Path(r["source_path"]).name == filename
    ]

    assert len(matches) == 1, filename

    source = matches[0]

    data = git(
        "show",
        f'{COMMIT}:{source["source_path"]}'
    )

    assert hashlib.sha256(data).hexdigest() == (
        source["sha256"]
    )

    import io

    return list(csv.DictReader(
        io.StringIO(data.decode("utf-8-sig"))
    ))

figure_records = []
captions = []

def save_figure(fig, name, caption):

    for extension in ["pdf", "svg", "png"]:

        path = FIGURES / f"{name}.{extension}"

        fig.savefig(
            path,
            format=extension,
            dpi=600,
            facecolor="white"
        )

        assert path.exists()
        assert path.stat().st_size > 100

        figure_records.append({
            "figure": name,
            "format": extension,
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path),
            "size_bytes": path.stat().st_size
        })

    captions.append({
        "figure": name,
        "caption": caption
    })

    plt.close(fig)

    print(name, "| PDF + SVG + PNG | SAVED")

def grouped_adoption(ax, field, context=None):

    x = np.arange(4)
    width = 0.35

    for i, method in enumerate(METHODS):

        values = [
            rate(method, c, field, context)
            for c in CONDITIONS
        ]

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            label=method,
            color=COLORS[method]
        )

        label_bars(ax, bars)

    ax.set_xticks(x, SHORT)
    ax.set_xlabel("Exposure condition")
    ax.set_ylabel("Adoption (%)")
    clean_percent(ax)
    ax.legend(loc="upper left")

# ==========================================================
# FIGURE 01 — EXPERIMENTAL DESIGN
# ==========================================================

fig, ax = plt.subplots(figsize=(9.5, 5.5))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis("off")

def node(x, y, text, color, size=10):

    ax.text(
        x, y, text,
        ha="center",
        va="center",
        fontsize=size,
        bbox={
            "boxstyle": "round,pad=0.65",
            "facecolor": color,
            "edgecolor": "#666666",
            "linewidth": 0.8
        }
    )

def arrow(x1, y1, x2, y2):

    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": "->",
            "color": "#666666",
            "lw": 1.2
        }
    )

node(
    5, 5.3,
    "90 invented words\nMatched exposure material",
    "#F0F0F0"
)

node(
    5, 4.1,
    "2 x 2 factorial design\nFrequency x diversity\nLL / LH / HL / HH",
    "#F0F0F0"
)

arrow(5, 4.95, 5, 4.65)

node(
    2.2, 2.65,
    "ICL\nTarget-specific demonstrations\n720 responses",
    "#DCE8F4"
)

node(
    7.8, 2.65,
    "LoRA\nExisting trained adapters\n720 responses",
    "#F5DCE2"
)

node(
    5, 2.65,
    "BASE\n180 responses",
    "#EEEEEE"
)

arrow(4.4, 3.55, 2.2, 3.15)
arrow(5.6, 3.55, 7.8, 3.15)
arrow(5, 3.55, 5, 3.15)

node(
    5, 1.25,
    "Two evaluation contexts\nShipping and community events\n1,620 total responses",
    "#F0F0F0"
)

arrow(2.2, 2.15, 4.1, 1.75)
arrow(5, 2.15, 5, 1.75)
arrow(7.8, 2.15, 5.9, 1.75)

ax.text(
    5, 0.35,
    "Lexical adoption | Semantic adoption | Paired word-level statistics",
    ha="center",
    fontsize=10
)

save_figure(
    fig,
    "figure_01_matched_experimental_design",
    "Matched 90-word factorial comparison using existing LoRA "
    "adapters and target-specific ICL demonstrations. Exposure "
    "material is matched per word, not optimization budget."
)

# ==========================================================
# FIGURE 02 — LEXICAL ADOPTION
# ==========================================================

fig, ax = plt.subplots(figsize=(7.2, 4.5))

grouped_adoption(ax, "adopted")

ax.set_title("Matched lexical adoption")

save_figure(
    fig,
    "figure_02_lexical_adoption",
    "Lexical adoption across the four matched exposure "
    "conditions, pooled over both evaluation contexts."
)

# ==========================================================
# FIGURE 03 — FACTORIAL EFFECTS
# ==========================================================

fig, axes = plt.subplots(
    1, 2, figsize=(10, 4.5),
    sharey=True
)

for index, (ax, records, title) in enumerate([
    (axes[0], behavior_stats, "Lexical adoption"),
    (
        axes[1],
        [
            r for r in semantic_stats
            if r["outcome"] == "strict_semantic"
        ],
        "Strict semantic adoption (preliminary)"
    )
]):

    effects = ["frequency", "diversity", "interaction"]

    for i, method in enumerate(METHODS):

        for j, effect in enumerate(effects):

            matches = [
                r for r in records
                if r["scope"] == "pooled"
                and r["contrast"] == f"{method}_{effect}"
            ]

            assert len(matches) == 1

            row = matches[0]

            mean = float(row["effect_percentage_points"])
            low = float(row["ci95_low_pp"])
            high = float(row["ci95_high_pp"])

            xpos = j + (i - 0.5) * 0.22

            ax.errorbar(
                xpos, mean,
                yerr=[
                    [max(0, mean - low)],
                    [max(0, high - mean)]
                ],
                fmt="o",
                capsize=4,
                color=COLORS[method],
                label=method if j == 0 else None
            )

    ax.axhline(0, color="#888888", lw=0.8)
    ax.set_xticks(
        range(3),
        ["Frequency", "Diversity", "Interaction"]
    )
    ax.set_title(title)
    grid(ax)
    panel(ax, "AB"[index])
    ax.legend()

axes[0].set_ylabel("Factorial effect (percentage points)")

fig.tight_layout()

save_figure(
    fig,
    "figure_03_factorial_effects",
    "Word-level factorial effects with unadjusted 95% "
    "bootstrap confidence intervals. Holm-adjusted tests "
    "are reported in the accompanying statistical tables."
)

# ==========================================================
# FIGURE 04 — CONTEXT-SPECIFIC COMPARISON
# ==========================================================

fig, axes = plt.subplots(
    1, 2, figsize=(11, 4.5),
    sharey=True
)

for i, context in enumerate([
    "shipping", "community events"
]):

    grouped_adoption(
        axes[i],
        "adopted",
        context
    )

    axes[i].set_title(context.title())
    panel(axes[i], "AB"[i])

axes[1].set_ylabel("")

fig.tight_layout()

save_figure(
    fig,
    "figure_04_context_specific_adoption",
    "Lexical adoption in the historical shipping evaluation "
    "context and the additional community-events context."
)

# ==========================================================
# FIGURE 05 — STRICT SEMANTIC ADOPTION
# ==========================================================

fig, ax = plt.subplots(figsize=(7.2, 4.5))

grouped_adoption(ax, "semantic_adopted")

ax.set_title(
    "Strict semantic adoption (preliminary)"
)

save_figure(
    fig,
    "figure_05_strict_semantic_adoption",
    "Strict semantic adoption counts only CORRECT labels. "
    "Results retain mixed human and preliminary annotation status."
)

# ==========================================================
# FIGURE 06 — INCLUSIVE SEMANTIC ADOPTION
# ==========================================================

fig, axes = plt.subplots(
    1, 2, figsize=(11, 4.5),
    sharey=True
)

for i, method in enumerate(METHODS):

    ax = axes[i]

    strict = np.array([
        rate(method, c, "semantic_adopted")
        for c in CONDITIONS
    ])

    inclusive = np.array([
        rate(method, c, "semantic_adopted_inclusive")
        for c in CONDITIONS
    ])

    ax.bar(
        SHORT,
        strict,
        color=COLORS[method],
        label="Correct"
    )

    ax.bar(
        SHORT,
        inclusive - strict,
        bottom=strict,
        color="#DDCC77",
        label="Ambiguous"
    )

    for j, value in enumerate(inclusive):
        ax.text(
            j, value + 1.5,
            f"{value:.1f}",
            ha="center",
            fontsize=8
        )

    clean_percent(ax)
    ax.set_title(method)
    ax.set_xlabel("Exposure condition")
    ax.legend()
    panel(ax, "AB"[i])

axes[0].set_ylabel("Semantic adoption (%)")

fig.suptitle(
    "Strict and ambiguity-inclusive adoption (preliminary)"
)

fig.tight_layout()

save_figure(
    fig,
    "figure_06_inclusive_semantic_adoption",
    "Ambiguity-inclusive semantic adoption counts CORRECT "
    "and AMBIGUOUS labels. Ambiguous responses are displayed "
    "separately rather than relabeled as correct."
)

# ==========================================================
# FIGURE 07 — CONDITIONAL SEMANTIC PRECISION
# ==========================================================

fig, axes = plt.subplots(
    1, 2, figsize=(11, 4.5)
)

for i, outcome in enumerate([
    "strict_semantic",
    "inclusive_semantic"
]):

    ax = axes[i]

    selected = [
        r for r in precision
        if r["scope"] == "pooled"
        and r["outcome"] == outcome
    ]

    order = CONDITIONS + ["ALL"]

    lookup = {
        r["model_condition"]: r
        for r in selected
    }

    assert set(lookup) == set(order)

    x = np.arange(5)

    for j, method in enumerate(METHODS):

        key = f"{method.lower()}_precision_percent"

        values = [
            float(lookup[c][key])
            for c in order
        ]

        bars = ax.bar(
            x + (j - 0.5) * 0.35,
            values,
            0.35,
            color=COLORS[method],
            label=method
        )

        label_bars(ax, bars)

    ax.set_xticks(x, SHORT + ["All"])
    ax.set_title(
        "Strict precision" if i == 0
        else "Inclusive precision"
    )

    clean_percent(ax)
    ax.legend()
    panel(ax, "AB"[i])

axes[0].set_ylabel("Precision among lexical adoptions (%)")

fig.suptitle(
    "Conditional semantic precision (preliminary)"
)

fig.tight_layout()

save_figure(
    fig,
    "figure_07_conditional_semantic_precision",
    "Conditional semantic precision uses lexically adopted "
    "responses as the denominator. The denominators differ "
    "between methods; these are descriptive ratios."
)

# ==========================================================
# FIGURE 08 — CAUSAL LAYER LOCALIZATION
# ==========================================================

fig, axes = plt.subplots(
    1, 2, figsize=(11, 4.5)
)

ax = axes[0]

for field, color, label in [
    ("rescue_nats", "#4477AA", "Rescue"),
    ("suppression_nats", "#228833", "Suppression")
]:

    selected = sorted([
        r for r in profiles
        if r["method"] == "ICL"
        and r["effect_field"] == field
    ], key=lambda r: int(r["layer"]))

    assert len(selected) == 28

    ax.plot(
        [int(r["layer"]) for r in selected],
        [
            float(r["within_profile_normalized_effect"])
            for r in selected
        ],
        marker="o",
        markersize=3,
        color=color,
        label=label
    )

ax.axvline(21, ls="--", color="#888888", lw=1)
ax.set_title("ICL activation patching")
ax.set_xlabel("Transformer layer")
ax.set_ylabel("Within-profile normalized effect")
ax.legend()
grid(ax)
panel(ax, "A")

ax = axes[1]

for condition, short, color in zip(
    CONDITIONS, SHORT, CONDITION_COLORS
):

    selected = sorted([
        r for r in profiles
        if r["method"] == "LoRA"
        and json.loads(
            r["profile_group"]
        )["model_condition"] == condition
    ], key=lambda r: int(r["layer"]))

    assert len(selected) == 8

    ax.plot(
        [int(r["layer"]) for r in selected],
        [
            float(r["within_profile_normalized_effect"])
            for r in selected
        ],
        marker="o",
        markersize=4,
        color=color,
        label=short
    )

ax.axvline(21, ls="--", color="#888888", lw=1)
ax.set_title("LoRA adapter ablation")
ax.set_xlabel("Adapted transformer layer")
ax.set_ylabel("Within-profile normalized effect")
ax.set_xticks(range(20, 28))
ax.legend(ncol=2)
grid(ax)
panel(ax, "B")

fig.tight_layout()

save_figure(
    fig,
    "figure_08_causal_layer_localization",
    "Separate within-method causal layer profiles. Each "
    "profile is divided by its maximum absolute mean effect. "
    "ICL patching and LoRA ablation are not equivalent "
    "interventions or common causal effect sizes."
)

# ==========================================================
# FIGURE 09 — FREE-GENERATION VALIDATION
# ==========================================================

fig, axes = plt.subplots(
    1, 2, figsize=(11, 4.5)
)

icl_labels = [
    "Clean", "Corrupt", "Rescue", "Suppression"
]

icl_counts = [
    icl_value(
        f"{name.lower()} free-generation target uses"
    )
    for name in icl_labels
]

ax = axes[0]

bars = ax.bar(
    icl_labels,
    [100 * n / 26 for n in icl_counts],
    color="#4477AA"
)

for bar, count in zip(bars, icl_counts):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1.5,
        f"{int(count)}/26",
        ha="center",
        fontsize=9
    )

ax.set_title("ICL intervention experiment")
ax.set_ylabel("Lexical adoption (%)")
ax.set_ylim(0, 55)
grid(ax)
panel(ax, "A")

lora_generation = frozen_table(
    "lora_free_generation_statistical_summary.csv"
)

# Original free-generation outcomes are reconstructed
# from the frozen per-response generation artifact.

generation_path = (
    "experiments/lora/results/phase3/"
    "lora_free_generation_scores.jsonl"
)

generation_bytes = git(
    "show",
    f"{COMMIT}:{generation_path}"
)

source_checksums_extra = {
    generation_path:
        hashlib.sha256(generation_bytes).hexdigest()
}

generation_rows = [
    json.loads(line)
    for line in generation_bytes.decode().splitlines()
    if line.strip()
]

assert len(generation_rows) == 4500

interventions = [
    "full_adapter",
    "layer_21_disabled",
    "layer_24_disabled",
    "global_up_disabled",
    "global_gate_disabled",
    "all_adapters_disabled"
]

intervention_labels = [
    "Full", "L21 off", "L24 off",
    "Up off", "Gate off", "All off"
]

lora_rates = []
lora_counts = []

for intervention in interventions:

    selected = [
        r for r in generation_rows
        if r["model_condition"] in CONDITIONS
        and r["intervention"] == intervention
    ]

    assert len(selected) == 720, intervention

    count = sum(r["adopted"] for r in selected)

    lora_counts.append(count)
    lora_rates.append(pct(count, len(selected)))

ax = axes[1]

bars = ax.bar(
    intervention_labels,
    lora_rates,
    color="#CC6677"
)

for bar, count in zip(bars, lora_counts):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1.5,
        f"{count}/720",
        ha="center",
        fontsize=8
    )

ax.set_title("LoRA ablation experiment")
ax.set_ylabel("Lexical adoption (%)")
ax.set_ylim(0, 55)
ax.tick_params(axis="x", rotation=20)
grid(ax)
panel(ax, "B")

fig.tight_layout()

save_figure(
    fig,
    "figure_09_free_generation_validation",
    "Original within-method free-generation intervention "
    "experiments. ICL uses 26 scenarios per intervention; "
    "LoRA uses 720 responses per intervention. These are "
    "separate experiments, not matched causal comparisons."
)

# ==========================================================
# FIGURE 10 — SEMANTIC REPRESENTATION EVIDENCE
# ==========================================================

fig, axes = plt.subplots(
    1, 2, figsize=(11, 4.8)
)

measurements = [
    "mean alignment margin gain",
    "real-minus-irrelevant",
    "real-minus-swap"
]

values = [
    icl_value(m)
    for m in measurements
]

ax = axes[0]

bars = ax.bar(
    [
        "Exposure\nalignment",
        "Real vs.\nirrelevant",
        "Real vs.\nmeaning swap"
    ],
    values,
    color="#4477AA"
)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.002,
        f"{value:.3f}",
        ha="center",
        fontsize=9
    )

ax.set_ylim(0, max(values) * 1.35)
ax.set_title("ICL layer-21 alignment evidence")
ax.set_ylabel("Original cosine-margin contrast")
grid(ax)
panel(ax, "A")

ax = axes[1]

families = {
    r["family_id"]: r
    for r in lora_families
}

selected = [
    families["F08"],
    families["F09"],
    families["F10"]
]

significant = [
    int(r["significant_tests"])
    for r in selected
]

non_significant = [
    int(r["non_significant_valid_tests"])
    for r in selected
]

labels = [
    "Semantic\nalignment",
    "Representation-\nbehavior",
    "Representation-\nablation"
]

ax.bar(
    labels,
    significant,
    color="#228833",
    label="Significant"
)

ax.bar(
    labels,
    non_significant,
    bottom=significant,
    color="#DDDDDD",
    label="Not significant"
)

for i, (s, n) in enumerate(zip(
    significant, non_significant
)):
    ax.text(
        i, s + n + 1.5,
        f"{s}/{s+n}",
        ha="center",
        fontsize=9
    )

ax.set_ylim(0, 76)
ax.set_ylabel("Number of original tests")
ax.set_title("LoRA representation evidence")
ax.legend()
grid(ax)
panel(ax, "B")

fig.tight_layout()

save_figure(
    fig,
    "figure_10_semantic_representation_evidence",
    "Original ICL cosine-margin contrasts and LoRA "
    "multiple-comparison-corrected representation test "
    "counts. Panels use different metrics and do not "
    "constitute a direct quantitative method comparison."
)

# ==========================================================
# SUPPLEMENTARY 01 — STATISTICAL SUMMARY
# ==========================================================

fig, ax = plt.subplots(figsize=(8, 4.5))

test_groups = [
    behavior_stats,
    [
        r for r in semantic_stats
        if r["outcome"] == "strict_semantic"
    ],
    [
        r for r in semantic_stats
        if r["outcome"] == "inclusive_semantic"
    ]
]

significant = [
    sum(
        r["significant_holm"].lower() == "true"
        for r in group
    )
    for group in test_groups
]

non_significant = [
    len(group) - s
    for group, s in zip(test_groups, significant)
]

labels = [
    "Lexical",
    "Strict semantic",
    "Inclusive semantic"
]

ax.bar(
    labels,
    significant,
    color="#228833",
    label="Significant"
)

ax.bar(
    labels,
    non_significant,
    bottom=significant,
    color="#DDDDDD",
    label="Not significant"
)

for i, (s, n) in enumerate(zip(
    significant, non_significant
)):
    ax.text(
        i, s+n+1,
        f"{s}/{s+n}",
        ha="center"
    )

ax.set_ylim(0, 50)
ax.set_ylabel("Number of tests")
ax.set_title("Matched statistical analysis")
ax.legend()
grid(ax)

save_figure(
    fig,
    "supplementary_01_statistical_summary",
    "Counts of significant and non-significant matched "
    "tests after correction within their original Holm families. "
    "Semantic analyses remain preliminary."
)

# ==========================================================
# SUPPLEMENTARY 02 — ANNOTATION PROVENANCE
# ==========================================================

fig, ax = plt.subplots(figsize=(7.2, 4.5))

human_counts = []
preliminary_counts = []

for method in METHODS:

    selected = [
        r for r in semantic
        if r["method"] == method
        and r["adopted"]
    ]

    counts = Counter(
        r["semantic_annotation_type"]
        for r in selected
    )

    human_counts.append(counts["human_recorded"])
    preliminary_counts.append(counts["preliminary_ai"])

ax.bar(
    METHODS,
    human_counts,
    color="#228833",
    label="Existing human annotation"
)

ax.bar(
    METHODS,
    preliminary_counts,
    bottom=human_counts,
    color="#DDCC77",
    label="Preliminary annotation"
)

for i, (h, p) in enumerate(zip(
    human_counts, preliminary_counts
)):

    if h:
        ax.text(i, h/2, str(h), ha="center")

    ax.text(
        i, h+p/2,
        str(p),
        ha="center"
    )

ax.set_ylabel("Lexically adopted responses")
ax.set_title("Semantic annotation provenance")
ax.legend()
grid(ax)

save_figure(
    fig,
    "supplementary_02_annotation_provenance",
    "Human and preliminary annotation coverage among "
    "lexically adopted responses. Human coverage is unequal "
    "between the methods."
)

# ==========================================================
# SUPPLEMENTARY 03 — AMBIGUITY SENSITIVITY
# ==========================================================

fig, ax = plt.subplots(figsize=(7.2, 5.5))

selected = [
    r for r in sensitivity
    if r["scope"] == "pooled"
]

for family, color, label in [
    ("direct_method", "#4477AA", "Method contrasts"),
    ("factorial", "#CC6677", "Factorial contrasts")
]:

    group = [
        r for r in selected
        if r["family"] == family
    ]

    ax.scatter(
        [float(r["strict_effect_pp"]) for r in group],
        [float(r["inclusive_effect_pp"]) for r in group],
        color=color,
        label=label,
        s=45,
        alpha=0.85
    )

all_values = [
    float(r[key])
    for r in selected
    for key in [
        "strict_effect_pp",
        "inclusive_effect_pp"
    ]
]

lo = min(all_values) - 5
hi = max(all_values) + 5

ax.plot(
    [lo, hi], [lo, hi],
    ls="--",
    color="#888888",
    lw=1
)

ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel("Strict effect (percentage points)")
ax.set_ylabel("Inclusive effect (percentage points)")
ax.set_title("Semantic ambiguity sensitivity")
ax.legend()
grid(ax)

save_figure(
    fig,
    "supplementary_03_ambiguity_sensitivity",
    "Pooled strict and ambiguity-inclusive semantic "
    "contrast estimates. The diagonal denotes equal "
    "effect estimates under the two annotation rules."
)

# ==========================================================
# SUPPLEMENTARY 04 — TRAINING EXPOSURE AUDIT
# ==========================================================

training = frozen_table(
    "lora_sensitivity_training_exposure_and_optimization_step_audit.csv"
)

assert len(training) == 4

training_lookup = {
    r["model_condition"]: r
    for r in training
}

assert set(training_lookup) == set(CONDITIONS)

training_fields = list(training[0])

step_candidates = [
    "optimization_steps",
    "training_steps",
    "configured_iterations",
    "configured_iters",
    "training_iterations",
    "iterations",
    "iters",
    "num_iterations",
    "optimizer_steps"
]

step_field = next(
    (
        field for field in step_candidates
        if field in training_fields
    ),
    None
)

if step_field is None:

    # Identify the actual source field by the audited
    # four-condition optimization-step values.

    expected_steps = [644, 651, 2414, 2549]

    candidates = []

    for field in training_fields:

        try:
            values = [
                int(float(training_lookup[c][field]))
                for c in CONDITIONS
            ]
        except (ValueError, TypeError):
            continue

        if values == expected_steps:
            candidates.append(field)

    assert candidates, training_fields

    step_field = candidates[0]

examples = [
    int(training_lookup[c]["training_examples"])
    for c in CONDITIONS
]

steps = [
    int(float(training_lookup[c][step_field]))
    for c in CONDITIONS
]

assert examples == [429, 434, 1609, 1699]
assert steps == [644, 651, 2414, 2549]

fig, axes = plt.subplots(
    1, 2, figsize=(9, 4.5)
)

for i, (ax, values, title) in enumerate([
    (axes[0], examples, "Training examples"),
    (axes[1], steps, "Optimization steps")
]):

    bars = ax.bar(
        SHORT,
        values,
        color=CONDITION_COLORS
    )

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width()/2,
            value + max(values)*0.025,
            str(value),
            ha="center",
            fontsize=9
        )

    ax.set_ylim(0, max(values)*1.2)
    ax.set_title(title)
    ax.set_xlabel("Exposure condition")
    ax.set_ylabel("Count")
    grid(ax)
    panel(ax, "AB"[i])

fig.tight_layout()

save_figure(
    fig,
    "supplementary_04_training_exposure",
    "Original LoRA training example and optimization-step "
    "counts. Frequency and optimization budget covary."
)

# ==========================================================
# SUPPLEMENTARY 05 — REPRESENTATION RELATIONSHIPS
# ==========================================================

fig, axes = plt.subplots(
    1, 2, figsize=(10, 4.5)
)

correlations = [
    icl_value(
        "patching rescue vs alignment mean profile"
    ),
    icl_value(
        "patching rescue vs alignment last profile"
    )
]

ax = axes[0]

bars = ax.bar(
    ["Mean pooling", "Last pooling"],
    correlations,
    color="#4477AA"
)

for bar, value in zip(bars, correlations):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        value + 0.025,
        f"{value:.3f}",
        ha="center"
    )

ax.set_ylim(0, 1.1)
ax.set_ylabel("Pearson correlation")
ax.set_title("ICL layer-profile relationships")
grid(ax)
panel(ax, "A")

ax = axes[1]

selected = [
    families["F09"],
    families["F10"]
]

labels = [
    "Representation-\nbehavior",
    "Representation-\nablation"
]

sig = [
    int(r["significant_tests"])
    for r in selected
]

non = [
    int(r["non_significant_valid_tests"])
    for r in selected
]

ax.bar(
    labels, sig,
    color="#228833",
    label="Significant"
)

ax.bar(
    labels, non,
    bottom=sig,
    color="#DDDDDD",
    label="Not significant"
)

for i, (s, n) in enumerate(zip(sig, non)):
    ax.text(
        i, s+n+1.5,
        f"{s}/{s+n}",
        ha="center"
    )

ax.set_ylim(0, 76)
ax.set_ylabel("Number of original tests")
ax.set_title("LoRA word-level relationships")
ax.legend()
grid(ax)
panel(ax, "B")

fig.tight_layout()

save_figure(
    fig,
    "supplementary_05_representation_relationships",
    "ICL descriptive correlations across dependent layers "
    "and LoRA word-level relationship test counts. These "
    "different units of analysis are retained separately."
)

# ==========================================================
# SUPPLEMENTARY 06 — HUMAN VERIFICATION BOUNDS
# ==========================================================

fig, ax = plt.subplots(figsize=(7.2, 4.5))

for i, method in enumerate(METHODS):

    selected = [
        r for r in bounds
        if r["scope"] == "pooled"
        and r["method"] == method
        and r["model_condition"] == "ALL"
    ]

    assert len(selected) == 1

    row = selected[0]

    lower = float(row["minimum_semantic_percent"])
    upper = float(row["maximum_semantic_percent"])
    observed = float(
        row["observed_strict_semantic_percent"]
    )

    assert lower <= observed <= upper

    ax.vlines(
        i, lower, upper,
        color=COLORS[method],
        lw=4,
        alpha=0.65
    )

    ax.scatter(
        i, observed,
        color=COLORS[method],
        edgecolor="black",
        zorder=3,
        s=65
    )

    ax.text(
        i+0.08, observed,
        f"{observed:.1f}%",
        va="center"
    )

ax.set_xticks(range(2), METHODS)
ax.set_xlim(-0.5, 1.5)
ax.set_ylim(0, 100)
ax.set_ylabel("Strict semantic adoption (%)")
ax.set_title("Human-verification uncertainty bounds")
grid(ax)

save_figure(
    fig,
    "supplementary_06_verification_bounds",
    "Extreme bounds obtained by treating all preliminary "
    "semantic annotations as unresolved. These are not "
    "statistical confidence intervals."
)

# ==========================================================
# 3. PUBLICATION TABLES
# ==========================================================

table_records = []

def save_table(name, records):

    path = TABLES / f"{name}.csv"

    write_csv(path, records)

    assert len(read_csv(path)) == len(records)

    table_records.append({
        "table": name,
        "path": str(path.relative_to(ROOT)),
        "records": len(records),
        "sha256": sha256(path)
    })

    print(name, "|", len(records), "rows | SAVED")

adoption_table = []

for method in ["BASE", "ICL", "LoRA"]:

    conditions = (
        ["BASE"]
        if method == "BASE"
        else CONDITIONS + ["ALL"]
    )

    for condition in conditions:

        selected = select(
            method,
            None if condition == "ALL" else condition
        )

        n = len(selected)
        lexical = sum(r["adopted"] for r in selected)
        strict = sum(r["semantic_adopted"] for r in selected)
        inclusive = sum(
            r["semantic_adopted_inclusive"]
            for r in selected
        )

        adoption_table.append({
            "method": method,
            "condition": condition,
            "responses": n,
            "lexical_adoptions": lexical,
            "lexical_percent": pct(lexical, n),
            "strict_semantic_adoptions": strict,
            "strict_semantic_percent": pct(strict, n),
            "inclusive_semantic_adoptions": inclusive,
            "inclusive_semantic_percent": pct(inclusive, n),
            "strict_conditional_precision_percent": (
                pct(strict, lexical) if lexical else None
            ),
            "semantic_annotation_status": (
                "mixed_human_preliminary"
            )
        })

save_table(
    "table_01_matched_adoption",
    adoption_table
)

save_table(
    "table_02_lexical_statistics",
    behavior_stats
)

save_table(
    "table_03_semantic_statistics",
    semantic_stats
)

save_table(
    "table_04_conditional_precision",
    precision
)

save_table(
    "table_05_mechanistic_evidence",
    read_csv(
        RESULTS / "matched_mechanistic_evidence_matrix.csv"
    )
)

save_table(
    "table_06_annotation_provenance",
    provenance
)

save_table(
    "table_07_training_exposure",
    training
)

save_table(
    "table_08_ambiguity_sensitivity",
    sensitivity
)

# ==========================================================
# 4. FIGURE CAPTIONS AND PUBLICATION INDEX
# ==========================================================

caption_path = FIGURES / "figure_captions.csv"

write_csv(caption_path, captions)

caption_md = FIGURES / "figure_captions.md"

lines = [
    "# Matched ICL–LoRA comparison figures",
    "",
    "LL: low frequency, low diversity.",
    "LH: low frequency, high diversity.",
    "HL: high frequency, low diversity.",
    "HH: high frequency, high diversity.",
    "",
    "Semantic results retain mixed human/preliminary "
    "annotation provenance.",
    ""
]

for item in captions:

    lines.extend([
        "## " + item["figure"],
        "",
        item["caption"],
        ""
    ])

caption_md.write_text("\n".join(lines))

index_path = FIGURES / "publication_figure_index.csv"

write_csv(index_path, figure_records)

# ==========================================================
# 5. FINAL VALIDATION
# ==========================================================

assert len(captions) == 16
assert len(figure_records) == 48
assert len(table_records) == 8

assert Counter(
    r["format"] for r in figure_records
) == {
    "pdf": 16,
    "svg": 16,
    "png": 16
}

from PIL import Image

for record in figure_records:

    path = ROOT / record["path"]

    assert sha256(path) == record["sha256"]

    if record["format"] == "png":

        with Image.open(path) as image:

            image.verify()

        with Image.open(path) as image:

            dpi = image.info.get("dpi")

            assert dpi is not None
            assert abs(dpi[0] - 600) < 1
            assert abs(dpi[1] - 600) < 1

    elif record["format"] == "pdf":

        assert path.read_bytes().startswith(b"%PDF")

    elif record["format"] == "svg":

        assert "<svg" in path.read_text()

for record in table_records:

    assert sha256(
        ROOT / record["path"]
    ) == record["sha256"]

for relative, expected in source_checksums.items():

    assert sha256(ROOT / relative) == expected

for relative, expected in source_checksums_extra.items():

    data = git("show", f"{COMMIT}:{relative}")

    assert hashlib.sha256(data).hexdigest() == expected

for name, expected in audit_checksums.items():

    assert sha256(PROTOCOLS / name) == expected

assert git("status", "--porcelain") == repo_status_before
assert git("rev-parse", "HEAD") == head_before

output_checksums = {
    record["path"]: record["sha256"]
    for record in figure_records + table_records
}

for path in [
    caption_path,
    caption_md,
    index_path
]:

    output_checksums[
        str(path.relative_to(ROOT))
    ] = sha256(path)

audit = {
    "step": 173,
    "source_commit": COMMIT,
    "main_figures": 10,
    "supplementary_figures": 6,
    "total_figures": 16,
    "export_formats": ["pdf", "svg", "png"],
    "png_dpi": 600,
    "total_figure_files": 48,
    "publication_tables": 8,
    "figure_caption_records": 16,
    "verified_local_sources": len(source_checksums),
    "verified_frozen_source_tables": 49,
    "additional_frozen_source_checksums": (
        source_checksums_extra
    ),
    "upstream_audit_checksums": audit_checksums,
    "source_checksums": source_checksums,
    "figure_files": figure_records,
    "table_files": table_records,
    "output_checksums": output_checksums,
    "script_sha256": sha256(Path(__file__)),
    "matplotlib_version": matplotlib.__version__,
    "numpy_version": np.__version__,
    "semantic_annotation_status": "mixed_human_preliminary",
    "new_training": False,
    "new_inference": False,
    "new_hypothesis_tests": False,
    "original_repository_modified": False,
    "git_commit": False,
    "git_push": False,
    "runtime_seconds": round(time.time() - START, 3),
    "status": "comparison_publication_figures_complete"
}

audit_path = (
    PROTOCOLS / "matched_comparison_figure_generation_audit.json"
)

write_json(audit_path, audit)

print("\n" + "=" * 80)
print("FINAL VALIDATION")
print("=" * 80)

print("Upstream source checksums: PASSED")
print("Frozen Git source checksums: PASSED")
print("Output checksums: PASSED")
print("Main figures: 10/10")
print("Supplementary figures: 6/6")
print("Total figures: 16/16")
print("PDF exports: 16/16")
print("SVG exports: 16/16")
print("PNG exports: 16/16")
print("PNG resolution: 600 DPI VERIFIED")
print("Total figure files: 48/48")
print("Publication tables: 8/8")
print("Figure captions: 16/16")
print("Total checksummed outputs:", len(output_checksums))
print("Original repository modified: False")
print("New training: False")
print("New inference: False")
print("Git commit: False")
print("Git push: False")
print("Runtime:", audit["runtime_seconds"], "seconds")
print("Figures:", FIGURES)
print("Tables:", TABLES)
print("Audit:", audit_path)

print("\nSTEP 173 COMPLETE")
