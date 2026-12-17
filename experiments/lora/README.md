# LoRA Track

This track asks whether invented words learned through **parameter adaptation** are adopted and used correctly, and which adapter components are responsible.

- **Base model:** `mlx-community/Qwen2.5-1.5B-Instruct-4bit`
- **Framework:** MLX on Apple Silicon (macOS)
- **Words:** 90 invented WinoDict words. 50 are used for discovery and 40 as specificity controls in Phase 5.
- **Design:** a 2 × 2 factorial of exposure **frequency** (nominally 4 vs. 16 exposures per word; a few words have fewer, see `data/datasets/exposures/experiment_report.json`) and contextual **diversity** (low, high), plus the untrained base model.

| Condition | Training examples | Training iterations |
|---|---|---|
| `low_freq_low_div` | 429 | 644 |
| `low_freq_high_div` | 434 | 651 |
| `high_freq_low_div` | 1,609 | 2,414 |
| `high_freq_high_div` | 1,699 | 2,549 |

All four adapters share these settings: LoRA rank 8, scale 20, dropout 0, learning rate 1e-5, Adam, batch size 2, adapters on the last 8 transformer layers (20–27, all seven projections), training seed 0. Configurations are in `configs/<condition>/adapter_config.json`. Exact example counts and checksums for every condition are in `protocols/phase1/lora_experiment_manifest.json`.

---

## Folder layout

```
lora/
├── configs/                  adapter training configurations (one per condition)
├── data/
│   ├── datasets/
│   │   ├── exposures/        candidate, reviewed and final exposure sentences
│   │   ├── mlx_v2/           final training files used for the four adapters
│   │   └── evaluation/       evaluation prompts (180) and the balanced word list
│   ├── original_results/     main evaluation outputs (900 responses) and human review
│   └── supplementary_results/ pilots and judge-verification samples (not used for headline results)
├── scripts/                  all code (see "Scripts by phase")
├── protocols/phase1–5/       manifests, checksums, limitations, statistical protocol
├── results/phase1–5/         output tables
└── figures/phase5/           publication figures (PDF, PNG, SVG)
```

---

## Phases

| Phase | Question | Main outputs |
|---|---|---|
| 1. Baseline and audit | How often does each adapter produce the word, and is the use correct? | `results/phase1/final_analysis/` |
| 2. Scoring set-up | Can a word's log-probability be scored after a fixed response prefix, and can individual adapters be switched off cleanly? | `results/phase2/`, `protocols/phase2/lora_phase2_manifest.json` |
| 3. Causal ablation | Which adapter layers and projections are needed for adoption? Is the effect specific to the trained word? Does it hold in free generation? | `results/phase3/` |
| 4. Representations | Do adapted hidden states align the invented word with its real English meaning? | `results/phase4/` |
| 5. Statistics and figures | Word-level inference across all experiment families, plus sensitivity analyses | `results/phase5/`, `figures/phase5/` |

Ablation works by setting the LoRA scale of selected modules to zero at inference time. With all adapters disabled the output matches the base model exactly, and restoring the scale reproduces the original output exactly (`protocols/phase2/lora_phase2_manifest.json`).

---

## Key results

**Phase 1: lexical adoption** (180 responses per condition, greedy decoding):

| Condition | Adoption |
|---|---|
| Base model | 0 / 180 (0.0%) |
| Low frequency, low diversity | 44 / 180 (24.4%) |
| Low frequency, high diversity | 66 / 180 (36.7%) |
| High frequency, low diversity | 74 / 180 (41.1%) |
| High frequency, high diversity | 129 / 180 (71.7%) |

Of the 313 adopted responses, 134 were reviewed by a human: 84 correct, 34 incorrect and 16 ambiguous. The semantic adoption ranges in `results/phase1/final_analysis/FINAL_RESULTS.md` extrapolate from these reviewed subsets. They are bounds, not confidence intervals.

**Phase 3: adapter ablation in free generation** (lexical adoptions out of the 720 adapter responses, 4 adapters × 180 prompts; the base model is not ablated):

| Intervention | Adoptions |
|---|---|
| Full adapters | 313 |
| Layer 24 adapter disabled | 199 |
| Layer 21 adapter disabled | 81 |
| Up-projections disabled (all layers) | 5 |
| Gate projections disabled (all layers) | 3 |
| All adapters disabled | 0 |

Phase 5 statistical tests are in `results/phase5/lora_phase5_all_statistical_tests.csv`. Holm correction is applied within each primary family and Benjamini–Hochberg FDR within exploratory families. The protocol is in `protocols/phase5/lora_phase5_statistical_protocol.json`.

---

## Scripts by phase

The scripts were written over several iterations. Names ending in `_v2`, `_v3` or `_v4`, and scripts starting with `test_`, are later versions or pilot checks. The table marks which version produced the results in this repository.

| Phase | Script | Role | Status |
|---|---|---|---|
| 1 | `generate_exposures.py`, `generate_exposures_v2.py` | Early drafts of exposure generation (local LLM via Ollama), writing `candidate_exposures*.jsonl` | Drafts; not used for training |
| 1 | `review_exposures.py`, `filter_substitution.py`, `test_substitution.py`, `test_blind_meaning.py` | Screen exposures for meaning leakage and substitution validity | Quality checks |
| 1 | `build_experiment.py` | Generate exposure sentences for each training word (`qwen2.5:7b` via Ollama), swap in the invented word, and select them per condition → `experiment_candidates.jsonl`, `experiment_report.json` | **Final** |
| 1 | `build_lora.py` | First training-file builder | Superseded |
| 1 | `build_lora_v2.py` | Build the `mlx_v2/` training files used for all four adapters | **Final** |
| 1 | `evaluate_pilot.py`, `evaluate_pilot_v2.py`, `evaluate_pilot_v3.py`, `evaluate_lora.py` | Pilot evaluations | Pilot only |
| 1 | `evaluate_lora_full.py` | Main evaluation: 5 models × 180 prompts → `lora_eval_full.jsonl` | **Final** |
| 1 | `judge_semantics.py`, `judge_semantics_v4.py` | Automated semantic judging | Diagnostic only, not ground truth |
| 1 | `manual_review.py`, `review_balanced.py` | Human review interfaces | **Final** |
| 1 | `finalize_analysis.py` | Phase 1 tables, factorial logistic model, figures | **Final** |
| 2 | `score_prefix_mlx.py` | Teacher-forced prefix scoring and adapter-disabling validation | **Final** |
| 3 | `run_layer_ablation_mlx.py` | Disable one adapted layer at a time | **Final** |
| 3 | `run_projection_ablation_mlx.py` | Disable one projection type at a time | **Final** |
| 3 | `run_specificity_controls_mlx.py` | Target vs. control-word continuations | **Final** |
| 3 | `run_free_generation_mlx.py` | Free generation under each intervention | **Final** |
| 3 | `prepare_generation_semantic_review.py`, `judge_generation_semantics.py`, `test_semantic_judge_v2.py` | Semantic review set-up for Phase 3 generations; the automated judges were tested and rejected | **Final** (review preparation) |
| 4 | `test_hidden_state_extraction_mlx.py`, `run_hidden_state_extraction_mlx.py` | Hidden-state extraction (pilot, then full) | **Final** |
| 4 | `compute_semantic_alignment.py`, `analyze_semantic_robustness.py` | Alignment between the invented word and its reference meaning, with robustness checks | **Final** |
| 4 | `integrate_representation_ablation.py`, `analyze_representation_relationships.py` | Link representation measures to ablation and behavior | **Final** |
| 4 | `freeze_phase4_analysis.py` | Write Phase 4 manifests and checksums | **Final** |
| 5 | `analyze_factorial_statistics.py`, `analyze_layer_statistics.py`, `analyze_projection_statistics.py`, `analyze_specificity_statistics.py`, `analyze_free_generation_statistics.py`, `analyze_semantic_generation_statistics.py`, `analyze_semantic_representation_statistics.py` | Word-level statistics for each experiment family | **Final** |
| 5 | `complete_phase5_statistics.py` | Combine families, apply multiplicity correction, run sensitivity analyses | **Final** |
| 5 | `generate_publication_figures.py` | Figures in `figures/phase5/` | **Final** |

---

## Running the scripts

1. Use macOS on Apple Silicon with Python 3.11 and the packages in `../comparison/requirements-frozen.txt` (`mlx` 0.32.4, `mlx-lm` 0.32.2).
2. **Adapter weights are not included.** `.gitignore` excludes `*.safetensors`. To regenerate them, train each condition with `mlx_lm.lora` using `configs/<condition>/adapter_config.json` and `data/datasets/mlx_v2/<condition>/train.jsonl`. The configs expect output in `adapters_v3/<condition>`.
3. **Paths:** the scripts were run from the original LoRA working directory, where `data/`, `results/` and `adapters_v3/` sat at the top level. In this repository the data and results have been reorganized under `data/datasets`, `data/original_results`, `data/supplementary_results` and `results/phase*/`. Adjust the path constants at the top of each script, or recreate the original layout, before re-running.
4. The generation and scoring scripts require the adapters. The Phase 5 statistics and figure scripts run from the saved tables alone.

---

## Limitations

These are documented in full in `protocols/phase1/methodological_limitations.md`.

- Exposure frequency is confounded with optimization length (644–651 vs. 2,414–2,549 iterations).
- Each condition has one trained adapter (seed 0), so variability between training runs is not estimated.
- Evaluation uses greedy decoding only.
- Lexical adoption (the word appears) is reported separately from semantic correctness.
- Semantic labels beyond the 134 human-reviewed responses are preliminary.
- The Phase 5 statistical protocol was written after the descriptive results had been seen. It is labelled a retrospective frozen analysis plan.
