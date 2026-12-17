# Phase 1 — Behavioral Audit and Case Selection

Curated outputs derived from the original frozen-Qwen behavioral study, including semantic review and preparation of cases for mechanistic analysis. Raw generation CSVs live in [`../../data/original_results/`](../../data/original_results/).

| File | Rows | Description |
| --- | ---: | --- |
| [`qwen_12unique_semantic_annotations_FINAL.csv`](qwen_12unique_semantic_annotations_FINAL.csv) | 56 | Final AI-assisted, human-reviewed labels for all twelve-exposure target-word occurrences. |
| [`icl_successful_prefixes_all_50_v2.csv`](icl_successful_prefixes_all_50_v2.csv) | 50 | Meaning-correct positive-context generations with extracted continuation prefixes and review metadata. |
| [`icl_successful_prefixes_balanced_31_v2.csv`](icl_successful_prefixes_balanced_31_v2.csv) | 31 | Deterministically balanced candidate pool, maximum two selected responses per word. |
| [`icl_pilot_8words_all_pairs.csv`](icl_pilot_8words_all_pairs.csv) | 14 | Matched success/non-adoption observational cases spanning eight pilot words. |
| [`icl_pilot_8words_clean_subset.csv`](icl_pilot_8words_clean_subset.csv) | 10 | Lower-confound pilot subset excluding strong local semantic cues and invalid grammatical cases. |

At twelve unique exposures, **53/400** positive-context generations contained the target word; **50** of these uses were judged semantically correct, **2 incorrect**, and **1 ambiguous**. The **56-row** annotation table includes three negative-context occurrences as well. The final annotations were assisted by AI and reviewed by **one human reviewer**; inter-annotator agreement was not measured.

**Methodological distinctions:** A target-word occurrence is not the same as a meaning-correct use. The observational success/non-adoption pairs differ in random seed and generated history and are not themselves causal interventions. The selected mechanistic cases are enriched for successful words; they are not a random sample of all 40 words.

The analysis and selection steps are documented in [`../../code_notebooks/02_ICL_Data_Audit.ipynb`](../../code_notebooks/02_ICL_Data_Audit.ipynb).
