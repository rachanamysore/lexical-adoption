# Matched ICL–LoRA comparison figures

LL: low frequency, low diversity.
LH: low frequency, high diversity.
HL: high frequency, low diversity.
HH: high frequency, high diversity.

Semantic results retain mixed human/preliminary annotation provenance.

## figure_01_matched_experimental_design

Matched 90-word factorial comparison using existing LoRA adapters and target-specific ICL demonstrations. Exposure material is matched per word, not optimization budget.

## figure_02_lexical_adoption

Lexical adoption across the four matched exposure conditions, pooled over both evaluation contexts.

## figure_03_factorial_effects

Word-level factorial effects with unadjusted 95% bootstrap confidence intervals. Holm-adjusted tests are reported in the accompanying statistical tables.

## figure_04_context_specific_adoption

Lexical adoption in the historical shipping evaluation context and the additional community-events context.

## figure_05_strict_semantic_adoption

Strict semantic adoption counts only CORRECT labels. Results retain mixed human and preliminary annotation status.

## figure_06_inclusive_semantic_adoption

Ambiguity-inclusive semantic adoption counts CORRECT and AMBIGUOUS labels. Ambiguous responses are displayed separately rather than relabeled as correct.

## figure_07_conditional_semantic_precision

Conditional semantic precision uses lexically adopted responses as the denominator. The denominators differ between methods; these are descriptive ratios.

## figure_08_causal_layer_localization

Separate within-method causal layer profiles. Each profile is divided by its maximum absolute mean effect. ICL patching and LoRA ablation are not equivalent interventions or common causal effect sizes.

## figure_09_free_generation_validation

Original within-method free-generation intervention experiments. ICL uses 26 scenarios per intervention; LoRA uses 720 responses per intervention. These are separate experiments, not matched causal comparisons.

## figure_10_semantic_representation_evidence

Original ICL cosine-margin contrasts and LoRA multiple-comparison-corrected representation test counts. Panels use different metrics and do not constitute a direct quantitative method comparison.

## supplementary_01_statistical_summary

Counts of significant and non-significant matched tests after correction within their original Holm families. Semantic analyses remain preliminary.

## supplementary_02_annotation_provenance

Human and preliminary annotation coverage among lexically adopted responses. Human coverage is unequal between the methods.

## supplementary_03_ambiguity_sensitivity

Pooled strict and ambiguity-inclusive semantic contrast estimates. The diagonal denotes equal effect estimates under the two annotation rules.

## supplementary_04_training_exposure

Original LoRA training example and optimization-step counts. Frequency and optimization budget covary.

## supplementary_05_representation_relationships

ICL descriptive correlations across dependent layers and LoRA word-level relationship test counts. These different units of analysis are retained separately.

## supplementary_06_verification_bounds

Extreme bounds obtained by treating all preliminary semantic annotations as unresolved. These are not statistical confidence intervals.
