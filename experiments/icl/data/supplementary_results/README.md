# Supplementary ICL: Demonstration Diversity vs. Repetition

These CSVs are from a **separate reconstructed generation/prompting procedure** used to explore whether repeated exposure to the *same* examples differs from exposure to distinct examples. They should **not** be combined into the original-function k = 0/1/3/6/12 curve.

| File | Records | Role |
| --- | ---: | --- |
| [`qwen_paired_6_vs_12_1200.csv`](qwen_paired_6_vs_12_1200.csv) | 1,200 | Paired comparison of six unique demonstrations versus twelve presentations of those six demonstrations repeated. |
| [`qwen_frozen_12repeated_600.csv`](qwen_frozen_12repeated_600.csv) | 600 | Standalone extraction of the twelve-repeated condition from the paired dataset; **not an extra independent run**. |
| [`qwen_frozen_12unique_600.csv`](qwen_frozen_12unique_600.csv) | 600 | Twelve-distinct-demonstration comparison under the supplementary prompting function. |

Positive-context occurrence counts under this *supplementary* procedure were **42/400 (10.5%)** for six unique demonstrations, **21/400 (5.25%)** for twelve repeated presentations, and **45/400 (11.25%)** for twelve distinct examples. These results suggest a potential role for diversity, but the difference is not a controlled proof that diversity alone is causal.

Use the `condition` and `exposure_count` fields to distinguish cases. For the original-function twelve-unique result of **53/400**, see [`../original_results/qwen_original_function_12unique_600.csv`](../original_results/qwen_original_function_12unique_600.csv).
