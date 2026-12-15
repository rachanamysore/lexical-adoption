# Lexical Adoption Experiment: Final Analysis

## Dataset
- Total LoRA responses: 900
- Experimental responses: 720
- Lexically adopted: 313
- Experimental lexical adoption: 43.47%
- Unique human annotations: 134

## Lexical adoption
- BASE: 0/180 (0.00%)
- high_freq_high_div: 129/180 (71.67%)
- high_freq_low_div: 74/180 (41.11%)
- low_freq_high_div: 66/180 (36.67%)
- low_freq_low_div: 44/180 (24.44%)

## Human-validated semantic adoption estimates
- high_freq_high_div: 50.17%–59.72%
- high_freq_low_div: 27.41%–35.63%
- low_freq_high_div: 24.44%–28.11%
- low_freq_low_div: 12.78%–14.44%

## Interpretation and limitations
- Semantic estimates are extrapolations from human-reviewed adopted responses.
- The human-reviewed subsets may not be random or representative.
- Ambiguity bounds are not confidence intervals.
- V2 is diagnostic and should not be treated as ground truth.
- Lexical adoption is calculated separately from semantic correctness.
- Regression uses word-clustered standard errors; interpretation depends on the experimental sampling design.
- The baseline is excluded from the 2x2 factorial analysis.

## Generated figures
- figures/01_lexical_adoption.png
- figures/02_semantic_adoption.png
- figures/03_human_annotations.png
- figures/04_v2_confusion_matrix.png