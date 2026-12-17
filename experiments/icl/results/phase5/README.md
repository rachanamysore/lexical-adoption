# Phase 5 — Cross-Phase Integration and Reporting Audit

Synthesis artifacts that connect the Phase 1 behavioral observations, Phase 2 activation interventions, Phase 3 generation diagnostics, and Phase 4 semantic representation controls. **Phase 5 does not add a new model-training experiment.**

## Evidence and verification tables

| File | Purpose |
| --- | --- |
| [`phase5_51A_cross_phase_evidence_matrix.csv`](phase5_51A_cross_phase_evidence_matrix.csv) | Claims, sources, evidence types, and interpretation limits across research phases. |
| [`phase5_51A_key_numerical_results.csv`](phase5_51A_key_numerical_results.csv) | Compact numerical findings and their source artifacts. |
| [`phase5_52_methodological_issues_register.csv`](phase5_52_methodological_issues_register.csv) | Issue register with severity, supporting evidence, corrective action and status. |
| [`phase5_52_phase1_design_correction.csv`](phase5_52_phase1_design_correction.csv) | Explicit distinction between the **original matched main exposure series** and the **separate supplementary reconstructed-prompt study**. |
| [`phase5_52_source_verification_checks.csv`](phase5_52_source_verification_checks.csv) | Recorded checks linking reported results back to saved source artifacts. |

## Figures

- [`figure2_phase4_alignment_curve.png`](figure2_phase4_alignment_curve.png) — layer/exposure semantic alignment.
- [`figure3_meaning_swap_donor_attraction.png`](figure3_meaning_swap_donor_attraction.png) — meaning-swap and donor-reference comparisons.
- [`figure4_depth_profile_comparison.png`](figure4_depth_profile_comparison.png) — descriptive depth-profile comparison.
- [`phase5_52_corrected_phase1_design_figure.png`](phase5_52_corrected_phase1_design_figure.png) — original-versus-supplementary design comparison.

## Important Phase 1 design correction (I01)

The **original k = 0/1/3/6/12 series uses matched words, scenarios, and seed values**. The original k=6 and twelve-unique conditions also have nested demonstration histories. They were not an unmatched collection of unrelated experiments. However, additional demonstrations change the contextual input; the observed increase is not proof of statistical saturation or of an effect isolated to repetition count.

The supplementary six-unique/twelve-repeated comparison uses a **different reconstructed generation procedure** and should not be placed onto the original curve as if procedures were identical. The issue register labels the corrected design description accordingly.

## Evidentiary boundaries

- **Occurrence** is not necessarily semantically appropriate usage.
- **Teacher-forced causal effects on a token** do not imply successful unconstrained generation.
- **Cosine similarity and layer-profile correlation** do not alone establish causal mediation, durable learning, or weight changes.
- The source-verification file records research checks; it is not a substitute for rerunning the complete pipeline from a fresh environment.

Underlying numerical data are in [`../phase1/`](../phase1/), [`../phase2/`](../phase2/), [`../phase3/`](../phase3/), and [`../phase4/`](../phase4/).
