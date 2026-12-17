# Phase 4 — Semantic Representation Protocols

Machine-readable records for representation extraction, semantic controls, and cross-phase comparisons with the same frozen Qwen2.5-1.5B-Instruct model.

| File | Experiment |
| --- | --- |
| [`phase4_43A_experiment_record.json`](phase4_43A_experiment_record.json) | Layerwise extraction of semantic probe representations. |
| [`phase4_44C_experiment_record.json`](phase4_44C_experiment_record.json) | Matched irrelevant-exposure control. |
| [`phase4_44D_experiment_record.json`](phase4_44D_experiment_record.json) | Meaning-swap histories that retain target word identity while changing exposure meaning. |
| [`phase4_44E_experiment_record.json`](phase4_44E_experiment_record.json) | Donor-meaning attraction under swapped exposure histories. |
| [`phase4_45A_experiment_record.json`](phase4_45A_experiment_record.json) | Descriptive comparison between Phase 2 intervention effects and Phase 4 representation profiles. |

The central representation analyses span **40 invented words**, exposure counts **k = 1, 3, 6, 12**, and **28 model layers**. Where applicable, summaries compare mean-subword pooling and final-subword pooling. The primary 4.4D and 4.4E tests use **layer 21 at k = 12** and account for reciprocal donor-pair structure in uncertainty estimates.

**Interpretation:** Cosine-alignment differences describe context-sensitive representation geometry. They do not by themselves show independent storage of word meaning, persistent parameter learning, or causal mediation of spontaneous generation. Semantic references and donor mappings have methodological limitations described in the experiment records.

Results are in [`../../results/phase4/`](../../results/phase4/); these compact summaries do not include every raw high-dimensional representation tensor.
