# Matched ICL vs. LoRA Comparison

This folder compares the two ways of introducing a new word on **the same 90 invented words, the same exposure sentences and the same evaluation prompts**:

- **LoRA:** the four existing adapters from `../lora/` (frequency × diversity).
- **ICL:** the frozen base model, given each word's own training sentences from the matching LoRA condition as in-prompt demonstrations.

The design matches the **exposure material per word**. It does not match optimization or compute: LoRA trains on all words together, while ICL sees one word's demonstrations at a time.

| Setting | Value |
|---|---|
| Base model | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (MLX, Apple Silicon) |
| Words | 90 |
| Conditions | `low_freq_low_div`, `low_freq_high_div`, `high_freq_low_div`, `high_freq_high_div` |
| Evaluation contexts | shipping (primary), community events (secondary) |
| Demonstration groups | 360 (90 words × 4 conditions): 4 demonstrations per word in low-frequency conditions, 16 in high-frequency ones, 3,600 in total |
| Evaluation prompts | 180 |
| Responses | 1,620: 720 ICL, 720 LoRA, 180 base. Of the 900 LoRA and base responses, the 450 shipping responses are reused from the original LoRA evaluation and the 450 community-events responses are new. |
| Decoding | greedy, temperature 0, at most 100 new tokens |
| Training-prompt overlap | 0 evaluation prompts appear in any training file |

This ICL set-up differs from the 40-word ICL track in `../icl/`: different model precision (4-bit MLX vs. float16 PyTorch), different words, and different demonstrations. Its numbers should not be pooled with that track.

---

## Results

**Lexical adoption** (whether the response contains the invented word; no annotation needed), from `results/publication_tables/table_01_matched_adoption.csv`:

| Condition | ICL | LoRA |
|---|---|---|
| Low frequency, low diversity | 110 / 180 (61.1%) | 29 / 180 (16.1%) |
| Low frequency, high diversity | 129 / 180 (71.7%) | 50 / 180 (27.8%) |
| High frequency, low diversity | 139 / 180 (77.2%) | 68 / 180 (37.8%) |
| High frequency, high diversity | 165 / 180 (91.7%) | 113 / 180 (62.8%) |
| **All** | **543 / 720 (75.4%)** | **260 / 720 (36.1%)** |
| Base model | 0 / 180 | |

The LoRA rates here are lower than in `../lora/` (313 / 720) because the second evaluation context is different: the LoRA track used education, which this comparison replaces with community events. The shipping responses are the same in both.

ICL exceeds LoRA in every condition and both contexts, with Holm-adjusted p ≤ 0.001 for every condition-level contrast (`results/matched_behavioral_statistics.csv`). Within each method, both higher frequency and higher diversity increase adoption (pooled, Holm-adjusted). Whether frequency or diversity helps one method more than the other (method × frequency and method × diversity) is not significant after Holm correction.

**Semantic adoption** (`results/matched_semantic_statistics.csv`): strict semantic adoption is 56.1% for ICL vs. 24.6% for LoRA. Overall ICL minus LoRA is +31.5 percentage points, 95% CI [24.7, 38.6].

> **Annotation status: provisional.** All 543 ICL uses and 197 of the 260 LoRA uses are labelled by preliminary AI annotation. Only 63 LoRA uses carry earlier human labels. The blinded human review sheet (`data/semantic_review/matched_semantic_blinded_human_review.csv`, 729 cases) has not yet been filled in. Label sources are broken down by method, condition and context in `results/matched_semantic_annotation_provenance.csv`, and ambiguity-inclusive vs. strict results in `results/matched_semantic_ambiguity_sensitivity.csv`.

**Mechanistic synthesis** (`results/matched_mechanistic_synthesis.md`) sets the ICL activation-patching results beside the LoRA adapter-ablation results. It compares them **descriptively**: the two interventions measure different causal quantities, so their effect sizes are not treated as equivalent.

---

## Folder layout

```
comparison/
├── data/
│   ├── matched_demonstration_groups.jsonl   per-word demonstrations for each condition
│   ├── matched_evaluation_prompts.jsonl     the 180 evaluation prompts
│   ├── matched_icl_jobs.jsonl               ICL generation jobs
│   ├── matched_new_lora_jobs.jsonl          new LoRA and base generation jobs
│   ├── existing_shipping_responses.jsonl    reused original LoRA responses
│   └── semantic_review/                     annotation inputs, mappings and the blinded human review sheet
├── scripts/                                 pipeline (run order below)
├── results/                                 statistics, summaries, synthesis
│   └── publication_tables/                  tables 01–08 for the report
├── figures/                                 figures 01–10 and supplementary 01–06 (PDF, PNG, SVG), with captions
├── protocols/                               statistical protocols, stage audits, environment, freeze manifest
└── requirements-frozen.txt                  pinned Python environment
```

---

## Pipeline (run order)

| Step | Script | Output |
|---|---|---|
| 1 | `prepare_matched_dataset.py` | `data/matched_*.jsonl`, `protocols/matched_comparison_manifest.json` |
| 2 | `test_matched_inference_mlx.py` | Inference pilot and reproduction check (`results/matched_inference_pilot.jsonl`, `matched_pilot_reproduction.jsonl`) |
| 3 | `run_matched_generation_mlx.py` | New generations (`results/matched_new_generation_scores.jsonl`) |
| 4 | `analyze_matched_behavioral_statistics.py` | Lexical adoption statistics (`results/matched_behavioral_*.csv`) |
| 5 | `prepare_matched_semantic_review.py` | Semantic review cases and blinded review sheet |
| 6 | `merge_matched_semantic_annotations.py` | Merged human and preliminary labels |
| 7 | `analyze_matched_semantic_statistics.py` | Semantic statistics (`results/matched_semantic_*.csv`) |
| 8 | `synthesize_matched_mechanistic_evidence.py` | Cross-method evidence tables and `matched_mechanistic_synthesis.md` |
| 9 | `generate_comparison_figures.py` | `figures/` |
| 10 | `freeze_comparison_research.py` | `protocols/comparison_final_*` (manifest and checksums) |

Steps 2–3 need the LoRA adapter weights (`adapters_v3/`), which are not in this repository; see `../lora/README.md`. Steps 4 onward run from the saved data and results.

**Paths:** the scripts expect the comparison folder at `~/lexical-adoption-comparison` and the main repository at `~/lexical-adoption` (`Path.home()` constants at the top of each script). Clone or symlink to those locations, or edit the constants, before running.

**Environment:** Python 3.11 on macOS (arm64), `mlx` 0.32.4, `mlx-lm` 0.32.2, `numpy` 2.4.6, `scipy` 1.17.1, `pandas` 3.1.1, `matplotlib` 3.11.2 (`protocols/comparison_software_environment.json`; full list in `requirements-frozen.txt`).

---

## Verifying the frozen files

`protocols/comparison_final_checksums.json` lists SHA-256 hashes for the 135 frozen files, and `protocols/comparison_final_manifest.sha256` checks the manifest itself. On the current `main` branch all 135 files match and the manifest check passes. `.gitattributes` keeps these files at LF line endings on every platform, so a fresh clone verifies on Windows too.

To verify, run this from inside `experiments/comparison/`:

```python
import hashlib, json
m = json.load(open("protocols/comparison_final_checksums.json"))
bad = [p for p, rec in m.items()
       if hashlib.sha256(open(p, "rb").read()).hexdigest() != rec["sha256"]]
print(f"{len(m) - len(bad)} / {len(m)} files match")
for p in bad:
    print("MISMATCH:", p)
```

Expected output: `135 / 135 files match`. To check the manifest itself, run `sha256sum -c comparison_final_manifest.sha256` from inside `protocols/`.

---

## Limitations

- Exposure material is matched; optimization budget, number of words seen together, and adaptation mechanism are not.
- One adapter per LoRA condition (seed 0); variability between training runs is unknown.
- Greedy decoding only.
- Semantic results are provisional until the blinded human review is completed.
- Confidence intervals are bootstrapped over words, and multiplicity is Holm-corrected within families (`protocols/matched_semantic_statistical_protocol.json`, `protocols/matched_behavioral_statistical_protocol.json`).
