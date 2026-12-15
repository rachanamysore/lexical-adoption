# LoRA Baseline: Methodological Limitations

## Training design

- Exposure frequency is confounded with optimization duration.
- The four conditions received 644, 651, 2414 and 2549 training iterations.
- Training budgets correspond to approximately three nominal epochs.
- Only one trained adapter is available per condition.
- All adapter configurations specify training seed 0.
- Between-training-run variability has not been estimated.

## Evaluation design

- All five conditions used identical sets of 180 prompts.
- Evaluation covers 90 unique invented words.
- All 900 evaluation responses have been audited.
- Generation uses temperature 0 and a maximum of 100 new tokens.
- No explicit evaluation seed is specified.
- Greedy decoding does not characterize variability under stochastic sampling.
- The original model revision has not yet been verified.
- Original generations have not been independently rerun.

## Lexical and semantic adoption

- Lexical adoption measures case-insensitive whole-word occurrence.
- Lexical occurrence does not establish semantic correctness.
- Of 313 adopted responses, 134 were human-reviewed.
- Human annotations comprise 84 correct, 34 incorrect and 16 ambiguous cases.
- All annotation IDs and response mappings have been verified.
- The representativeness of the reviewed subsets is not established.
- Semantic adoption estimates extrapolate from reviewed subsets.
- Ambiguity ranges are not statistical confidence intervals.
- Automated semantic judgments are diagnostic rather than ground truth.

## Statistical interpretation

- Factorial logistic regression uses 720 adapted-model responses.
- Standard errors are clustered by invented word.
- BASE is excluded from the factorial regression.
- Regression results have been independently reproduced.
- Statistical significance does not establish isolated causal effects.
- Word clustering does not account for between-adapter training variability.

## Comparison with ICL

- ICL and LoRA use different adaptation mechanisms.
- Model precision, execution frameworks and generation protocols differ.
- Direct numerical comparisons require additional controls.
- Mechanistic conclusions require separate intervention experiments.

## Reproducibility status

- Existing evaluation data, lexical adoption counts, human annotation
  counts, response mappings and regression results have been verified.
- This audit reproduces statistics from saved responses rather than
  independently reproducing model training and generation.
- Exact realized exposure distributions and train-evaluation overlap
  require further inspection.
- Original datasets, checkpoints and results are preserved.
