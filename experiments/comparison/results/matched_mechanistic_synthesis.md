# Cross-method mechanistic evidence synthesis

## Experimental foundation

Frozen source commit: `9ad3cac02f4270890b4fba1d1811710a0b5fa605`.

The matched behavioral experiment contains 90 invented words, four exposure conditions, two evaluation contexts and 1,620 responses.

## Matched behavioral and semantic results

| Outcome | Contrast | Effect (pp) | 95% CI | Holm p |
|---|---|---:|---|---:|
| strict_semantic | ICL_minus_LoRA_low_freq_low_div | 32.778 | [23.333, 42.222] | 0.000500 |
| strict_semantic | ICL_minus_LoRA_low_freq_high_div | 35.556 | [25.556, 45.556] | 0.000500 |
| strict_semantic | ICL_minus_LoRA_high_freq_low_div | 31.667 | [21.667, 41.667] | 0.000500 |
| strict_semantic | ICL_minus_LoRA_high_freq_high_div | 26.111 | [16.111, 36.111] | 0.000500 |
| strict_semantic | ICL_minus_LoRA_overall | 31.528 | [24.722, 38.611] | 0.000500 |
| inclusive_semantic | ICL_minus_LoRA_low_freq_low_div | 41.667 | [31.111, 51.667] | 0.000500 |
| inclusive_semantic | ICL_minus_LoRA_low_freq_high_div | 40.000 | [29.444, 50.556] | 0.000500 |
| inclusive_semantic | ICL_minus_LoRA_high_freq_low_div | 40.556 | [30.000, 50.556] | 0.000500 |
| inclusive_semantic | ICL_minus_LoRA_high_freq_high_div | 33.889 | [23.333, 44.444] | 0.000500 |
| inclusive_semantic | ICL_minus_LoRA_overall | 39.028 | [31.806, 46.111] | 0.000500 |

Semantic outcomes retain preliminary annotation status.

## Mechanistic comparison

### Learning Mechanism

**ICL:** Temporary conditioning on demonstrations

**LoRA:** Persistent low-rank parameter adaptation

The methods implement distinct routes to lexical adoption through context and adapted parameters.

### Layer Localization

**ICL:** Layer-wise activation patching

**LoRA:** Layer-wise adapter ablation

Layer localization can be compared descriptively while retaining intervention-specific effect definitions.

### Attention And Mlp

**ICL:** Component-level activation interventions

**LoRA:** Attention and MLP projection adapter ablation

Component interventions address different causal questions and do not establish equivalent effect sizes.

### Lexical Specificity

**ICL:** Cross-word and residual transfer controls

**LoRA:** Target versus control continuation contrasts

Both experiment families evaluate specificity using their own control constructions.

### Generation Validation

**ICL:** Patched free generation and ranking controls

**LoRA:** Free generation under adapter ablation

Generation outcomes complement teacher-forced causal measurements.

### Semantic Representation

**ICL:** Exposure alignment and donor-based controls

**LoRA:** Relative semantic alignment against controls

Representational evidence is retained in its original metric and experimental setting.

### Matched Lexical Adoption

**ICL:** Matched target-specific demonstrations

**LoRA:** Matched per-word training exposure material

Direct behavioral contrasts use the same 90 words and two evaluation contexts.

### Matched Semantic Adoption

**ICL:** Matched generated responses

**LoRA:** Matched generated responses

Semantic comparisons preserve human and preliminary annotation provenance.

## Original ICL numerical findings

- phase: P1; measurement: positive target use; analysis_scope: k12; unit: count; value: 53; interpretation_notes: of 400 responses; source_artifact: Phase 1.pdf
- phase: P1; measurement: semantically correct target use; analysis_scope: k12; unit: count; value: 50; interpretation_notes: of 53 target uses; source_artifact: Phase 1.pdf
- phase: P1; measurement: positive target use rate; analysis_scope: k6; unit: percent; value: 12.5; interpretation_notes: nested-exposure descriptive; source_artifact: Phase 1.pdf
- phase: P1; measurement: positive target use rate; analysis_scope: k12; unit: percent; value: 13.25; interpretation_notes: 53/400; source_artifact: Phase 1.pdf
- phase: P2; measurement: clean-minus-corrupt first-token log probability; analysis_scope: held-out 13; unit: nats; value: 2.64168; interpretation_notes: 95% word-cluster bootstrap [1.43605, 4.09515]; source_artifact: Phase_2_Final_Research_Report_Steps_1-40.pdf
- phase: P2; measurement: layer21 rescue; analysis_scope: held-out 13; unit: nats; value: 2.74079; interpretation_notes: 95% bootstrap [1.78757, 3.94430]; source_artifact: Phase_2_Final_Research_Report_Steps_1-40.pdf
- phase: P2; measurement: layer21 suppression; analysis_scope: held-out 13; unit: nats; value: 2.60371; interpretation_notes: 95% bootstrap [1.84758, 3.51892]; source_artifact: Phase_2_Final_Research_Report_Steps_1-40.pdf
- phase: P3; measurement: clean free-generation target uses; analysis_scope: 26 scenarios; unit: count; value: 10; interpretation_notes: out of 26; source_artifact: Phase_3_Final_Research_Report_Final_With_Quoted_Prefix_Sensitivity.pdf
- phase: P3; measurement: corrupt free-generation target uses; analysis_scope: 26 scenarios; unit: count; value: 0; interpretation_notes: out of 26; source_artifact: Phase_3_Final_Research_Report_Final_With_Quoted_Prefix_Sensitivity.pdf
- phase: P3; measurement: rescue free-generation target uses; analysis_scope: 26 scenarios; unit: count; value: 0; interpretation_notes: out of 26; source_artifact: Phase_3_Final_Research_Report_Final_With_Quoted_Prefix_Sensitivity.pdf
- phase: P3; measurement: suppression free-generation target uses; analysis_scope: 26 scenarios; unit: count; value: 6; interpretation_notes: out of 26; paired 4 losses zero gains vs clean; p=.125; source_artifact: Phase_3_Final_Research_Report_Final_With_Quoted_Prefix_Sensitivity.pdf
- phase: P4.4A; measurement: mean alignment margin gain; analysis_scope: layer21 k12-k0; unit: cosine margin; value: 0.0472650103; interpretation_notes: 33/40 positive; source_artifact: phase4_44A_analysis/phase4_44A_layer_exposure_summary_280.csv
- phase: P4.4C; measurement: real-minus-irrelevant; analysis_scope: layer21 k12 mean; unit: cosine margin; value: 0.04935; interpretation_notes: 35/40 positive; CI [.034632,.065972]; source_artifact: Phase4_44C_Matched_Control_Analysis.zip
- phase: P4.4D; measurement: real-minus-swap; analysis_scope: layer21 k12 mean; unit: cosine margin; value: 0.049902215394797764; interpretation_notes: 32/40; CI [0.03203,0.06968]; source_artifact: phase4_44D_meaning_swap_summary.csv
- phase: P4.4E; measurement: donor-preference shift; analysis_scope: layer21 k12 mean; unit: cosine preference; value: 0.0881266462597733; interpretation_notes: 38/40; CI [0.06337,0.11389]; source_artifact: phase4_44E_donor_attraction_summary.csv
- phase: P4.5A; measurement: patching rescue vs alignment mean profile; analysis_scope: k12 28 layers; unit: Pearson r; value: 0.685324; interpretation_notes: dependent layers, descriptive; source_artifact: phase4_45A_integration/phase4_45A_layer_profile_correlations_16.csv
- phase: P4.5A; measurement: patching rescue vs alignment last profile; analysis_scope: k12 28 layers; unit: Pearson r; value: 0.915818; interpretation_notes: dependent layers, descriptive; source_artifact: phase4_45A_integration/phase4_45A_layer_profile_correlations_16.csv

## Original LoRA statistical family findings

- family_id: F01; family_name: frequency_diversity_factorial; planned_tests: 3; completed_tests: 3; valid_tests: 3; undefined_tests: 0; significant_tests: 3; non_significant_valid_tests: 0; correction: holm
- family_id: F02; family_name: layer_ablation; planned_tests: 32; completed_tests: 32; valid_tests: 32; undefined_tests: 0; significant_tests: 32; non_significant_valid_tests: 0; correction: holm
- family_id: F03; family_name: layer_21_vs_layer_24; planned_tests: 4; completed_tests: 4; valid_tests: 4; undefined_tests: 0; significant_tests: 4; non_significant_valid_tests: 0; correction: holm
- family_id: F04; family_name: projection_ablation; planned_tests: 56; completed_tests: 56; valid_tests: 56; undefined_tests: 0; significant_tests: 51; non_significant_valid_tests: 5; correction: holm
- family_id: F05; family_name: lexical_specificity; planned_tests: 40; completed_tests: 40; valid_tests: 40; undefined_tests: 0; significant_tests: 25; non_significant_valid_tests: 15; correction: holm
- family_id: F06; family_name: free_generation_interventions; planned_tests: 20; completed_tests: 20; valid_tests: 20; undefined_tests: 0; significant_tests: 20; non_significant_valid_tests: 0; correction: holm
- family_id: F07; family_name: semantic_generation_interventions; planned_tests: 20; completed_tests: 20; valid_tests: 20; undefined_tests: 0; significant_tests: 19; non_significant_valid_tests: 1; correction: holm
- family_id: F08; family_name: semantic_representation_alignment; planned_tests: 32; completed_tests: 32; valid_tests: 32; undefined_tests: 0; significant_tests: 0; non_significant_valid_tests: 32; correction: holm
- family_id: F09; family_name: representation_behavior_relationship; planned_tests: 64; completed_tests: 64; valid_tests: 64; undefined_tests: 0; significant_tests: 0; non_significant_valid_tests: 64; correction: fdr_bh
- family_id: F10; family_name: representation_ablation_relationship; planned_tests: 32; completed_tests: 32; valid_tests: 32; undefined_tests: 0; significant_tests: 1; non_significant_valid_tests: 31; correction: fdr_bh

## Reproducibility

Original numerical evidence is preserved with source paths, record numbers and SHA-256 fingerprints.

Normalized layer profiles are descriptive within-source profiles, not common causal effect sizes.

No new model training, inference or cross-method mechanistic hypothesis testing was performed.
