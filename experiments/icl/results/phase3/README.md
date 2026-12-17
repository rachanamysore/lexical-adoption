# Phase 3 — Causal Validation and Generation Diagnostics

Evaluation of how Phase 2's controlled internal-state changes relate to actual generation, and how the findings depend on the precise response prefix.

| File | Rows | Description |
| --- | ---: | --- |
| [`phase3_34_realcase_noop_controls.csv`](phase3_34_realcase_noop_controls.csv) | 52 | Identity/no-op and self-patching integrity checks across clean/corrupt conditions. |
| [`phase3_35_free_generation_104.csv`](phase3_35_free_generation_104.csv) | 104 | Unconstrained generated responses for 26 cases × 4 experimental conditions. |
| [`phase3_35_free_generation_104_ANNOTATED.csv`](phase3_35_free_generation_104_ANNOTATED.csv) | 104 | Generated responses joined with reviewed labels/notes. |
| [`phase3_35_semantic_labels_104.csv`](phase3_35_semantic_labels_104.csv) | 104 | Review labels for the generation experiment. |
| [`phase3_35_generation_summary.csv`](phase3_35_generation_summary.csv) | 4 | Condition-level target occurrence counts and rates. |
| [`phase3_top1_rank_104.csv`](phase3_top1_rank_104.csv) | 104 | First-token probability, rank, and top-1 diagnostics. |
| [`phase3_top1_rank_paired.csv`](phase3_top1_rank_paired.csv) | 26 | Case-level paired rank changes. |
| [`phase3_top1_rank_summary.csv`](phase3_top1_rank_summary.csv) | 4 | Rank/top-1 summaries by condition. |
| [`quoted_prefix_all_104.csv`](quoted_prefix_all_104.csv) | 104 | Quoted-prefix target-token sensitivity measurements. |
| [`quoted_prefix_paired.csv`](quoted_prefix_paired.csv) | 26 | Paired quoted-prefix comparisons. |
| [`quoted_prefix_summary.csv`](quoted_prefix_summary.csv) | 4 | Quoted-prefix condition summaries. |

**Reading the results:** The free-generation intervention did not establish a robust clean-to-corrupt **rescue of spontaneous lexical use**, despite substantial teacher-forced prediction effects in Phase 2. Target-token rank and top-1 outcomes refer only to the selected **single-token decision**. The quoted prefix changes the context and should be treated as a sensitivity analysis, not as a direct replication of unconstrained generation.

See [`../../protocols/phase3/`](../../protocols/phase3/) and [`../../code_notebooks/04_ICL_Causal_Validation.ipynb`](../../code_notebooks/04_ICL_Causal_Validation.ipynb).
