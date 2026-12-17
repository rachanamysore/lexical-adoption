# Original ICL Behavioral Results

Raw response records for the **main frozen-Qwen behavioral experiment**. These files support the exposure-response series at **k = 0, 1, 3, 6, and 12**; do not confuse them with the separate reconstructed-prompt study in [`../supplementary_results/`](../supplementary_results/).

| File | Records | Description |
| --- | ---: | --- |
| [`qwen_frozen_baseline_1200.csv`](qwen_frozen_baseline_1200.csv) | 1,200 | Baseline/low-exposure positive-scenario generations; the `exposure_count` field identifies the condition. |
| [`qwen_frozen_negative_600.csv`](qwen_frozen_negative_600.csv) | 600 | Negative-context generations from the earlier main-series conditions. |
| [`qwen_frozen_6exposures_600.csv`](qwen_frozen_6exposures_600.csv) | 600 | Six-exposure generations, including positive and negative scenarios. |
| [`qwen_original_function_12unique_600.csv`](qwen_original_function_12unique_600.csv) | 600 | Twelve-unique-exposure generations using the recovered **original generation function**. |
| [`qwen_original_12unique_semantic_review.csv`](qwen_original_12unique_semantic_review.csv) | 56 | Historical occurrence-only review sheet; semantic/grammar fields are unfilled here. **Not** the final annotation source. |

The first four files contain **3,000 trial records in total**, or 600 at each of five exposure levels. In the main series, positive-scenario target-word occurrences are **0/400, 0/400, 18/400, 50/400, and 53/400** at k = 0, 1, 3, 6, and 12, respectively. The corresponding negative-context counts are **0/200, 0/200, 9/200, 14/200, and 3/200**.

## Interpretation and schema

Typical columns include `word`, `exposure_count`, `scenario_id`, `scenario`, `seed`, `response`, and `target_used`; `test_type` is absent from the baseline file and was assigned during the audit without rewriting that CSV. `target_used` denotes a detected target-string occurrence, **not** verified semantic correctness.

The twelve-exposure file is a recovery run: its 56 target-containing responses matched historical saved records, but the missing historical full 600-row file could not be compared for every non-occurrence response. See the final reviewed annotation table at [`../../results/phase1/qwen_12unique_semantic_annotations_FINAL.csv`](../../results/phase1/qwen_12unique_semantic_annotations_FINAL.csv) for actual semantic/grammatical judgments.
