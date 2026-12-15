import os, json, csv, math
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results/final_analysis"
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]

def wilson(k, n, z=1.96):
    if not n:
        return (0, 0)
    p = k/n
    d = 1 + z*z/n
    center = (p + z*z/(2*n))/d
    margin = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return center-margin, center+margin

# ------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------
lora = load_jsonl("results/lora_eval_full.jsonl")
semantic = load_jsonl("results/semantic_judgments_v2.jsonl")

labels = {}

def add_label(rid, label):
    rid = int(rid)
    label = label.upper().strip()
    if rid in labels and labels[rid] != label:
        raise ValueError(f"Conflicting human labels for row {rid}")
    labels[rid] = label

with open("results/manual_audit_40.csv") as f:
    for r in csv.DictReader(f):
        add_label(r["row_id"], r["human_label"])

for path in [
    "results/manual_review_all.jsonl",
    "results/balanced_verification_labels.jsonl"
]:
    for r in load_jsonl(path):
        add_label(r["row_id"], r["label"])

conditions = [
    "high_freq_high_div",
    "high_freq_low_div",
    "low_freq_high_div",
    "low_freq_low_div"
]

names = ["High freq + High div", "High freq + Low div",
         "Low freq + High div", "Low freq + Low div"]

# ------------------------------------------------
# 2. LEXICAL ADOPTION STATISTICS
# ------------------------------------------------
lex = defaultdict(lambda: Counter())

for r in lora:
    c = r["condition"]
    lex[c]["n"] += 1
    lex[c]["adopted"] += int(bool(r["adopted"]))

lex_rows = []

print("\n========== LEXICAL ADOPTION ==========")

for c in ["BASE"] + conditions:
    n = lex[c]["n"]
    k = lex[c]["adopted"]
    lo, hi = wilson(k, n)
    rate = k/n if n else 0

    lex_rows.append({
        "condition": c,
        "total": n,
        "adopted": k,
        "not_adopted": n-k,
        "adoption_rate": rate,
        "wilson_95_lower": lo,
        "wilson_95_upper": hi
    })

    print(f"{c}: {k}/{n} = {100*rate:.2f}% "
          f"(95% Wilson CI: {100*lo:.1f}-{100*hi:.1f}%)")

with open(os.path.join(OUT, "lexical_adoption.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=lex_rows[0].keys())
    w.writeheader()
    w.writerows(lex_rows)

# ------------------------------------------------
# 3. HUMAN ANNOTATION STATISTICS
# ------------------------------------------------
human_stats = defaultdict(Counter)

for r in semantic:
    rid = int(r["row_id"])
    if rid in labels:
        human_stats[r["condition"]][labels[rid]] += 1

print("\n========== HUMAN ANNOTATIONS ==========")

human_rows = []
semantic_rows = []

for c, name in zip(conditions, names):
    s = human_stats[c]
    correct = s["CORRECT"]
    incorrect = s["INCORRECT"]
    ambiguous = s["AMBIGUOUS"]
    reviewed = correct + incorrect + ambiguous

    adoption = lex[c]["adopted"] / lex[c]["n"]

    lower = correct/reviewed if reviewed else 0
    upper = (correct+ambiguous)/reviewed if reviewed else 0

    sem_low = adoption*lower
    sem_high = adoption*upper

    human_rows.append({
        "condition": c,
        "reviewed": reviewed,
        "correct": correct,
        "incorrect": incorrect,
        "ambiguous": ambiguous
    })

    semantic_rows.append({
        "condition": c,
        "lexical_adoption": adoption,
        "human_correct": correct,
        "human_incorrect": incorrect,
        "human_ambiguous": ambiguous,
        "semantic_lower": sem_low,
        "semantic_upper": sem_high
    })

    print(f"\n{name}")
    print(f"Reviewed: {reviewed}")
    print(f"Correct / Incorrect / Ambiguous: "
          f"{correct}/{incorrect}/{ambiguous}")
    print(f"Estimated semantic adoption: "
          f"{100*sem_low:.2f}% - {100*sem_high:.2f}%")

with open(os.path.join(OUT, "human_annotations.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=human_rows[0].keys())
    w.writeheader()
    w.writerows(human_rows)

with open(os.path.join(OUT, "semantic_adoption_estimates.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=semantic_rows[0].keys())
    w.writeheader()
    w.writerows(semantic_rows)

# ------------------------------------------------
# 4. V2 HUMAN AGREEMENT (DIAGNOSTIC ONLY)
# ------------------------------------------------
v2 = {int(r["row_id"]): r["judge_label"].upper()
      for r in semantic}

cm = Counter()

for rid, human in labels.items():
    if human not in ("CORRECT", "INCORRECT"):
        continue
    if rid in v2:
        cm[(human, v2[rid])] += 1

print("\n========== V2 DIAGNOSTIC ==========")
for h in ["CORRECT", "INCORRECT"]:
    print(h, {
        p: cm[(h,p)] for p in ["CORRECT", "INCORRECT"]
    })

# ------------------------------------------------
# 5. FACTORIAL LOGISTIC REGRESSION
# ------------------------------------------------
print("\n========== FREQUENCY x DIVERSITY MODEL ==========")

try:
    import pandas as pd
    import statsmodels.formula.api as smf
    import statsmodels.api as sm

    df = pd.DataFrame([
        {
            "adopted": int(bool(r["adopted"])),
            "word": r["word"],
            "context": r["context"] if "context" in r else "unknown",
            "frequency": int(r["condition"].startswith("high")),
            "diversity": int(r["condition"].endswith("high_div")),
        }
        for r in lora if r["condition"] in conditions
    ])

    # Cluster standard errors by invented word.
    model = smf.glm(
        "adopted ~ frequency * diversity",
        data=df,
        family=sm.families.Binomial()
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": df["word"]}
    )

    print(model.summary())

    model_rows = []
    for term in model.params.index:
        beta = float(model.params[term])
        se = float(model.bse[term])
        p = float(model.pvalues[term])

        model_rows.append({
            "term": term,
            "log_odds": beta,
            "odds_ratio": math.exp(beta),
            "ci_lower_or": math.exp(beta-1.96*se),
            "ci_upper_or": math.exp(beta+1.96*se),
            "p_value": p
        })

    with open(os.path.join(OUT, "factorial_logistic_model.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=model_rows[0].keys())
        w.writeheader()
        w.writerows(model_rows)

except Exception as e:
    print("Regression unavailable:", repr(e))
    print("Lexical descriptive statistics and figures were still generated.")

# ------------------------------------------------
# 6. FIGURE 1: LEXICAL ADOPTION
# ------------------------------------------------
plot_conditions = conditions
rates = [lex[c]["adopted"]/lex[c]["n"]*100 for c in conditions]
errors = [
    [
        rates[i]-100*wilson(lex[c]["adopted"], lex[c]["n"])[0],
        100*wilson(lex[c]["adopted"], lex[c]["n"])[1]-rates[i]
    ]
    for i,c in enumerate(conditions)
]

fig, ax = plt.subplots(figsize=(9,5))
ax.bar(names, rates, yerr=list(zip(*errors)), capsize=5)
ax.set_ylabel("Lexical adoption (%)")
ax.set_title("Lexical Adoption Across Frequency and Diversity Conditions")
ax.set_ylim(0,100)
ax.tick_params(axis="x", rotation=15)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "01_lexical_adoption.png"), dpi=300)
plt.close(fig)

# ------------------------------------------------
# 7. FIGURE 2: SEMANTIC ADOPTION RANGES
# ------------------------------------------------
low = [r["semantic_lower"]*100 for r in semantic_rows]
high = [r["semantic_upper"]*100 for r in semantic_rows]

fig, ax = plt.subplots(figsize=(9,5))
x = range(4)
ax.bar(
    list(x), low,
    label="Ambiguous treated as incorrect"
)
ax.bar(
    list(x),
    [high[i]-low[i] for i in x],
    bottom=low,
    label="Ambiguity range"
)
ax.set_xticks(list(x), names, rotation=15)
ax.set_ylabel("Estimated semantic adoption (%)")
ax.set_title("Human-Validated Semantic Adoption Estimates")
ax.legend()
ax.set_ylim(0,70)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "02_semantic_adoption.png"), dpi=300)
plt.close(fig)

# ------------------------------------------------
# 8. FIGURE 3: HUMAN ANNOTATION COUNTS
# ------------------------------------------------
fig, ax = plt.subplots(figsize=(9,5))
x = range(4)
correct = [human_stats[c]["CORRECT"] for c in conditions]
incorrect = [human_stats[c]["INCORRECT"] for c in conditions]
ambiguous = [human_stats[c]["AMBIGUOUS"] for c in conditions]

ax.bar(list(x), correct, label="Correct")
ax.bar(list(x), incorrect, bottom=correct, label="Incorrect")
ax.bar(list(x), ambiguous,
       bottom=[correct[i]+incorrect[i] for i in x],
       label="Ambiguous")
ax.set_xticks(list(x), names, rotation=15)
ax.set_ylabel("Human annotations")
ax.set_title("Human Annotation Breakdown")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG, "03_human_annotations.png"), dpi=300)
plt.close(fig)

# ------------------------------------------------
# 9. FIGURE 4: V2 CONFUSION MATRIX
# ------------------------------------------------
matrix = [
    [cm[("CORRECT","CORRECT")], cm[("CORRECT","INCORRECT")]],
    [cm[("INCORRECT","CORRECT")], cm[("INCORRECT","INCORRECT")]]
]

fig, ax = plt.subplots(figsize=(6,5))
im = ax.imshow(matrix)
ax.set_xticks([0,1], ["V2 Correct", "V2 Incorrect"])
ax.set_yticks([0,1], ["Human Correct", "Human Incorrect"])
ax.set_title("V2 Semantic Judge vs Human Labels")

for i in range(2):
    for j in range(2):
        ax.text(j, i, str(matrix[i][j]),
                ha="center", va="center", fontsize=14)

fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "04_v2_confusion_matrix.png"), dpi=300)
plt.close(fig)

# ------------------------------------------------
# 10. FINAL REPORT
# ------------------------------------------------
total = sum(lex[c]["n"] for c in conditions)
adopted = sum(lex[c]["adopted"] for c in conditions)

report = [
    "# Lexical Adoption Experiment: Final Analysis",
    "",
    "## Dataset",
    f"- Total LoRA responses: {len(lora)}",
    f"- Experimental responses: {total}",
    f"- Lexically adopted: {adopted}",
    f"- Experimental lexical adoption: {100*adopted/total:.2f}%",
    f"- Unique human annotations: {len(labels)}",
    "",
    "## Lexical adoption",
]

for r in lex_rows:
    report.append(
        f"- {r['condition']}: {r['adopted']}/{r['total']} "
        f"({100*r['adoption_rate']:.2f}%)"
    )

report += ["", "## Human-validated semantic adoption estimates"]

for r in semantic_rows:
    report.append(
        f"- {r['condition']}: "
        f"{100*r['semantic_lower']:.2f}%–"
        f"{100*r['semantic_upper']:.2f}%"
    )

report += [
    "",
    "## Interpretation and limitations",
    "- Semantic estimates are extrapolations from human-reviewed adopted responses.",
    "- The human-reviewed subsets may not be random or representative.",
    "- Ambiguity bounds are not confidence intervals.",
    "- V2 is diagnostic and should not be treated as ground truth.",
    "- Lexical adoption is calculated separately from semantic correctness.",
    "- Regression uses word-clustered standard errors; interpretation depends on the experimental sampling design.",
    "- The baseline is excluded from the 2x2 factorial analysis.",
    "",
    "## Generated figures",
    "- figures/01_lexical_adoption.png",
    "- figures/02_semantic_adoption.png",
    "- figures/03_human_annotations.png",
    "- figures/04_v2_confusion_matrix.png",
]

with open(os.path.join(OUT, "FINAL_RESULTS.md"), "w") as f:
    f.write("\n".join(report))

print("\n========================================")
print("FINAL ANALYSIS GENERATED")
print("========================================")
print("Report:", os.path.join(OUT, "FINAL_RESULTS.md"))
print("Tables:", OUT)
print("Figures:", FIG)
print("Total human labels:", len(labels))
print("Experimental lexical adoption:", f"{100*adopted/total:.2f}%")
print("No original datasets were modified.")
