# Phase 2 — Mechanistic Activation-Patching Results

Saved numerical outputs for causal intervention on the **residual-stream state** of a frozen Qwen2.5-1.5B-Instruct model, at the last position of a controlled response prefix. The evaluation is predominantly **teacher-forced target-token log probability**, not spontaneous free generation.

## Main results

| File | Rows | Contents |
| --- | ---: | --- |
| [`icl_phase2_ABC_pilot_combined.csv`](icl_phase2_ABC_pilot_combined.csv) | 14 | Three pilot clean/corrupt behavioral comparisons: zero exposure, meaning swap, and identity replacement. |
| [`icl_phase2_crossword_patching_14cases.csv`](icl_phase2_crossword_patching_14cases.csv) | 98 | Exploratory layer/word patching outcomes. |
| [`phase2_confirmation_26cases.csv`](phase2_confirmation_26cases.csv) | 26 | Held-out 13-word × 2-scenario confirmation at layer 21. |
| [`phase2_confirmation_statistics.csv`](phase2_confirmation_statistics.csv) | 4 | Word-level means, bootstrap intervals, and sign-test summaries. |
| [`phase2_heldout_layer_sweep_all_layers.csv`](phase2_heldout_layer_sweep_all_layers.csv) | 728 | Held-out layer sweep (26 cases × 28 layers). |
| [`phase2_attn_mlp_all_results.csv`](phase2_attn_mlp_all_results.csv) | 1,248 | Attention/MLP component intervention outcomes. |
| [`phase2_final_component_bootstrap.csv`](phase2_final_component_bootstrap.csv) | 8 | Component-difference uncertainty summaries. |

## Exploratory specificity and geometry controls

- [`icl_phase2_multidonor_controls_98.csv`](icl_phase2_multidonor_controls_98.csv) — same-/different-word donor comparisons.
- [`icl_phase2_scenariomatched_controls_54.csv`](icl_phase2_scenariomatched_controls_54.csv) — scenario-matched donor sensitivity.
- [`icl_phase2_crossword_delta_controls_56.csv`](icl_phase2_crossword_delta_controls_56.csv) — cross-word difference-vector transfer.
- [`icl_phase2_residual_specificity_controls_56.csv`](icl_phase2_residual_specificity_controls_56.csv) — residual-specificity controls.
- [`icl_phase2_crossscenario_delta_transfer.csv`](icl_phase2_crossscenario_delta_transfer.csv) — within-word cross-scenario transfer.
- [`icl_phase2_shared_residual_component_transfers.csv`](icl_phase2_shared_residual_component_transfers.csv) — shared versus residual difference-vector contributions.

## Headline confirmation

For 13 held-out words / 26 scenarios, the clean-versus-meaning-swapped **first-token** log-probability gap averaged approximately **+2.642 nats** across words; layer-21 rescue averaged **+2.741 nats** and suppression **+2.604 nats**. These effects establish that changing internal states alters target-token predictions under the test setup; they do **not** isolate a uniquely lexical feature or guarantee natural use of the word.

See [`../../protocols/phase2/`](../../protocols/phase2/) and [`../../code_notebooks/03_ICL_Activation_Patching.ipynb`](../../code_notebooks/03_ICL_Activation_Patching.ipynb) for design and code. Do not interpret `rescue_fraction` as the percentage of neural meaning recovered.
