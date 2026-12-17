# The Dynamics of Lexical Adoption in Large Language Models

**How exposure shapes the emergence and generalization of new expressions**

COMS 4705 (Natural Language Processing), Columbia University · Fall 2026
Team: Ansh Goel, Dheeraj Gaba, Rachana Mysore · TA mentor: Jennifer Jane Ries

---

## Research question

When a language model sees an invented word (for example, *pircabard*, meaning "eager"), under what conditions does it start using that word in new contexts, does it use it with the right meaning, and what inside the model makes this happen?

We study one base model, **Qwen2.5-1.5B-Instruct**, under two ways of introducing a new word:

| Track | How the word is introduced | Model weights |
|---|---|---|
| **In-context learning (ICL)** | Example sentences containing the word are placed in the prompt (k = 0, 1, 3, 6, 12) | Frozen |
| **LoRA fine-tuning** | Rank-8 adapters are trained on exposure sentences in a 2 × 2 design (exposure frequency × contextual diversity) | Adapted |

A third folder holds a **matched comparison** between the two tracks on the same 90 words.

Each track answers the same three questions in order:

1. **What happens?** How often the model uses the word, and whether the use is semantically correct (reviewed by hand for meaning).
2. **What drives it?** Causal interventions: activation patching for ICL, adapter ablation for LoRA.
3. **How is the meaning represented?** Hidden-state alignment between the invented word and its real English meaning, with controls.

Invented words and definitions come from **WinoDict** (Eisenschlos et al., 2023), which replaces real English words with invented forms while keeping their definitions.

---

## Repository layout

```
.
├── README.md                     ← this file
├── data/                         ← shared WinoDict source files and the initial 128-word vocabulary
├── scripts/                      ← early vocabulary-building and exposure-design scripts (see scripts/README.md)
└── experiments/
    ├── icl/                      ← frozen-model in-context learning track (Colab notebooks, PyTorch)
    │   ├── code_notebooks/       ← 01–05: behavioral runs, data audit, patching, causal validation, representations
    │   ├── data/                 ← exposure datasets and raw generations (main series + supplementary)
    │   ├── protocols/            ← protocol and experiment records (phases 2–4)
    │   └── results/phase1–5/     ← output tables and figures by phase
    ├── lora/                     ← LoRA fine-tuning track (MLX scripts on Apple Silicon)
    │   ├── configs/              ← adapter training configurations for the four conditions
    │   ├── data/                 ← training data, evaluation prompts, raw evaluation outputs
    │   ├── scripts/              ← training, evaluation, ablation, representation and statistics scripts
    │   ├── protocols/phase1–5/   ← manifests, checksums, statistical protocol
    │   ├── results/phase1–5/     ← output tables
    │   └── figures/phase5/       ← publication figures
    └── comparison/               ← matched ICL-vs-LoRA comparison on the same 90 words
        ├── data/ scripts/ results/ figures/ protocols/
        └── requirements-frozen.txt
```

Every results folder in `experiments/icl/` has its own README describing its files. `experiments/lora/README.md` and `experiments/comparison/README.md` explain those tracks.

---

## Headline results

### ICL track (frozen Qwen2.5-1.5B-Instruct, 40 invented words)

| Finding | Result | Evidence |
|---|---|---|
| Use of the invented word in positive (meaning-appropriate) scenarios, k = 0 / 1 / 3 / 6 / 12 | 0 / 0 / 18 / 50 / 53 of 400 | `experiments/icl/data/original_results/` |
| Use in negative (meaning-inappropriate) scenarios, same k | 0 / 0 / 9 / 14 / 3 of 200 | same |
| Semantic correctness of the 53 positive uses at k = 12 (one reviewer; agreement not measured) | 50 correct, 2 incorrect, 1 ambiguous; grammar 37 natural / 17 awkward / 2 invalid (all 56 uses) | `experiments/icl/results/phase1/qwen_12unique_semantic_annotations_FINAL.csv` |
| Correct-meaning vs. meaning-swapped demonstrations, 13 held-out words (teacher-forced first-token log-probability) | +2.64 nats, 95% CI [1.44, 4.10]; 12 / 13 words positive | `experiments/icl/results/phase2/phase2_confirmation_26cases.csv` |
| Where the effect appears (residual-stream patching, held-out words) | Rescue rises sharply from 0.66 nats at layer 17 to 2.12 at layer 18 and 2.90 at layer 19; all 13 words positive at layers 18–19 | `experiments/icl/results/phase2/phase2_heldout_layer_sweep_all_layers.csv` |
| Does the patch change the chosen token? (prefix `The relevant term is "`) | Rescue made the target the top-1 token in 8 cases and removed it in 1 (p = 0.039, across 7 words); suppression removed it in 9 and added it in 1 (p = 0.021) | `experiments/icl/results/phase3/quoted_prefix_all_104.csv` |
| Does a single prompt-time patch change free generation? | No: rescue produced the word in 0 / 26 responses (clean prompt: 10 / 26) | `experiments/icl/results/phase3/phase3_35_free_generation_104.csv` |
| Is the representation meaning-sensitive? (layer 21, k = 12, mean-pooled) | Correct-meaning history vs. meaning-swapped history with equal word exposure: +0.050 cosine margin, CI [0.032, 0.070], 32 / 40 words; under the swap the word moves toward the donor's meaning (+0.088, CI [0.063, 0.114], 38 / 40 words) | `experiments/icl/results/phase4/phase4_44D_*`, `phase4_44E_*` |

The k = 0 / 1 / 3 / 6 / 12 series uses the same 40 words, scenarios and seeds (11, 22, 33, 44, 55) at every exposure level. A separate **supplementary** study compares 6 distinct, 12 repeated and 12 distinct demonstrations (42 / 21 / 45 of 400) using a reconstructed prompting function, so it is kept apart from the main series (`experiments/icl/data/supplementary_results/`).

### LoRA track (90 invented words, four adapters plus base model)

| Finding | Result | Evidence |
|---|---|---|
| Lexical adoption by condition (180 responses each) | Base 0%; low-frequency / low-diversity 24.4%; low-frequency / high-diversity 36.7%; high-frequency / low-diversity 41.1%; high-frequency / high-diversity 71.7% | `experiments/lora/results/phase1/final_analysis/FINAL_RESULTS.md` |
| Human review of adopted responses | 134 reviewed: 84 correct, 34 incorrect, 16 ambiguous | `experiments/lora/protocols/phase1/methodological_limitations.md` |
| Adapter ablation in free generation (lexical adoptions out of the 720 adapter responses: 4 adapters × 180 prompts) | Full adapters 313; layer 21 disabled 81; layer 24 disabled 199; up-projections disabled 5; gate projections disabled 3; all adapters disabled 0 | `experiments/lora/protocols/phase3/lora_phase3_manifest.json` |

Exposure frequency is confounded with training length (644–2,549 iterations), and each condition has a single trained adapter. See `experiments/lora/README.md`.

### Matched comparison (same 90 words, ICL vs. LoRA)

With the same exposure material per word, in-context demonstrations produced the invented word far more often than the trained adapters did. Pooled over the four conditions and both evaluation contexts, lexical adoption was 543 / 720 (75.4%) for ICL vs. 260 / 720 (36.1%) for LoRA. ICL was higher in every condition and both contexts (`experiments/comparison/results/matched_behavioral_statistics.csv`).

Semantic comparisons point the same way (strict semantic adoption: ICL minus LoRA +31.5 percentage points, 95% CI [24.7, 38.6]), but they rest mostly on **preliminary AI annotations**. All 543 ICL uses and 197 of the 260 LoRA uses are AI-labelled, and the 729-case blinded human review sheet is not yet filled in. Treat the semantic contrast as provisional. The comparison uses the 4-bit MLX model and target-specific demonstrations, so its ICL numbers are not directly comparable with the 40-word ICL track above. See `experiments/comparison/README.md`.

---

## Reproducing the work

The three tracks were run in different environments.

### ICL track: Google Colab, NVIDIA T4 GPU

| Package | Version recorded in the notebooks |
|---|---|
| PyTorch | 2.14.1+cu130 |
| Transformers | 4.57.6 |
| Accelerate | 1.16.0 |
| huggingface_hub | 0.36.2 |

Analysis cells also use `pandas`, `numpy`, `scipy` and `matplotlib`. The model is `Qwen/Qwen2.5-1.5B-Instruct` from Hugging Face, loaded in float16.

Run the notebooks in `experiments/icl/code_notebooks/` in order 01 → 05. They are an **archival record** of the Colab workflow, not a one-click pipeline: several cells read inputs from Google Drive or from browser uploads, and later notebooks assume files produced by earlier ones. The saved result tables in `experiments/icl/results/` are the authoritative outputs. See `experiments/icl/code_notebooks/README.md`.

### LoRA and comparison tracks: macOS on Apple Silicon (MLX)

- Base model: `mlx-community/Qwen2.5-1.5B-Instruct-4bit`
- Python 3.11, `mlx` 0.32.4, `mlx-lm` 0.32.2; full pinned list in `experiments/comparison/requirements-frozen.txt`
- Statistics: `pandas` 3.1.1, `numpy` 2.4.6, `scipy` 1.17.1, `statsmodels` 0.15.0
- Decoding: greedy, temperature 0, at most 100 new tokens

The scripts were run from the authors' local working directories. Several use hard-coded paths such as `~/lexical-adoption` and `~/lexical-adoption-comparison`, or paths relative to the original LoRA working directory. Set these before re-running. See the track READMEs.

---

## Not included in this repository

| Item | Reason | How to obtain |
|---|---|---|
| Trained LoRA adapter weights (`adapters_v3/`) | Binary weights excluded by `.gitignore` | Retrain with `experiments/lora/configs/` and the training data in `experiments/lora/data/datasets/mlx_v2/` |
| Base model weights | Downloaded from Hugging Face at run time | `Qwen/Qwen2.5-1.5B-Instruct` (ICL); `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (LoRA) |
| ICL Phase 4 hidden-state arrays (`*.npy`, up to about 100 MB each) | Size | Regenerated by `05_ICL_Semantic_Representations.ipynb` |

---

## Known limitations of the artifact

- **ICL notebooks** contain Google Drive paths and Colab upload/download cells. The Phase 1 notebook keeps one saved error from an exploratory cell; the archived result tables were not produced by that cell.
- **Comparison checksums:** all 135 files listed in `experiments/comparison/protocols/comparison_final_checksums.json` match their recorded SHA-256 hashes. `.gitattributes` keeps these files at LF line endings on every platform, so a fresh clone verifies on Windows too. How to check: see "Verifying the frozen files" in `experiments/comparison/README.md`.
- **Semantic labels:** the 56 ICL k = 12 uses were labelled by one reviewer, and inter-annotator agreement was not measured (`experiments/icl/results/phase1/README.md`). 134 LoRA responses were human-reviewed. The remaining labels in the later LoRA phases, and all ICL labels in the matched comparison, are preliminary AI annotations. Each results file marks its annotation status.
- **Statistical scope:** confidence intervals are bootstrapped over words (ICL Phases 2–3; LoRA Phase 5) or over donor pairs (ICL Phase 4). Results describe the words studied and are not adjusted for every comparison reported across phases.

---

## Where to find the evidence for each part of the report

| Report section | Folder |
|---|---|
| Stage 1: behavioral adoption (ICL) | `experiments/icl/data/original_results/`, `experiments/icl/results/phase1/` |
| Stage 1: behavioral adoption (LoRA) | `experiments/lora/results/phase1/` |
| Stage 2: causal interventions (ICL activation patching) | `experiments/icl/results/phase2/`, `experiments/icl/results/phase3/`, `experiments/icl/protocols/` |
| Stage 2: causal interventions (LoRA adapter ablation) | `experiments/lora/results/phase3/`, `experiments/lora/results/phase5/` |
| Stage 3: semantic representations | `experiments/icl/results/phase4/`, `experiments/lora/results/phase4/` |
| Cross-phase synthesis (ICL) | `experiments/icl/results/phase5/` |
| ICL vs. LoRA comparison | `experiments/comparison/` |

## Reference

Eisenschlos, J. M., Cole, J. R., Liu, F., & Cohen, W. W. (2023). WinoDict: Probing language models for in-context word acquisition. *EACL 2023*.
