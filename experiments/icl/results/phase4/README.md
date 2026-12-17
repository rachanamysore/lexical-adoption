# Phase 4 — Semantic Representation Results

Compact tables for exposure-dependent semantic alignment, alternative-history controls, donor attraction, and cross-phase comparisons, evaluated with **frozen Qwen2.5-1.5B-Instruct**.

| File | Rows | Purpose |
| --- | ---: | --- |
| [`phase4_44A_layer_exposure_summary_280.csv`](phase4_44A_layer_exposure_summary_280.csv) | 280 | Layer/exposure semantic alignment by pooling method. |
| [`phase4_44A_word_bootstrap_280.csv`](phase4_44A_word_bootstrap_280.csv) | 280 | Bootstrap uncertainty for alignment deltas. |
| [`phase4_44B_robustness_summary.json`](phase4_44B_robustness_summary.json) | — | Robustness checks and selected sensitivity outcomes. |
| [`phase4_44C_donor_matching_audit_40.csv`](phase4_44C_donor_matching_audit_40.csv) | 40 | Target-to-donor matching checks. |
| [`phase4_44C_layer_exposure_summary_224.csv`](phase4_44C_layer_exposure_summary_224.csv) | 224 | Real-history versus irrelevant-exposure representation control. |
| [`phase4_44D_meaning_swap_summary.csv`](phase4_44D_meaning_swap_summary.csv) | 224 | Intended-meaning alignment under real and meaning-swapped histories. |
| [`phase4_44E_donor_attraction_summary.csv`](phase4_44E_donor_attraction_summary.csv) | 224 | Shift toward the donor meaning under swapped exposure histories. |
| [`phase4_45A_all_layer_profiles_28.csv`](phase4_45A_all_layer_profiles_28.csv) | 28 | Descriptive comparison of Phase 2 intervention and Phase 4 alignment layer profiles. |
| [`phase4_45A_word_effect_correlations_24.csv`](phase4_45A_word_effect_correlations_24.csv) | 24 | Word-level descriptive cross-phase correlations. |

At the **prespecified layer-21, k=12, mean-subword** comparison, the real-minus-meaning-swap semantic margin averaged approximately **+0.04990** and the relative donor-preference shift approximately **+0.08813** across 40 words. The controls support context-sensitive alignment of invented-word representations but do not demonstrate an autonomous learned dictionary entry or causal mediation of free generation.

**Limitations:** Real and swapped histories differ in sentence context as well as meaning; donor pairing and reference construction impose constraints; representation-cosine analyses are correlational. The archive retains summaries rather than all raw high-dimensional activation tensors.

See [`../../protocols/phase4/`](../../protocols/phase4/) and [`../../code_notebooks/05_ICL_Semantic_Representations.ipynb`](../../code_notebooks/05_ICL_Semantic_Representations.ipynb).
