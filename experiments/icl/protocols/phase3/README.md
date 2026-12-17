# Phase 3 — Causal Validation Protocols

Experimental design and validation records for probing the behavioral significance of Phase 2's frozen-Qwen layer-21 intervention.

| File | Purpose |
| --- | --- |
| [`phase3_34_validation_summary.json`](phase3_34_validation_summary.json) | Identity/no-op and self-patching integrity-check summary. |
| [`phase3_35_experiment_record.json`](phase3_35_experiment_record.json) | Free-generation patching experiment configuration and outcome recording. |
| [`phase3_top1_rank_experiment_record.json`](phase3_top1_rank_experiment_record.json) | Fixed-prefix target-token rank/top-1 diagnostic specification. |
| [`prespecified_protocol.json`](prespecified_protocol.json) | Locked design for quoted-prefix sensitivity analysis. |
| [`quoted_prefix_experiment_record.json`](quoted_prefix_experiment_record.json) | Execution record for quoted-prefix sensitivity analysis. |

The study distinguishes **(1) intervention integrity**, **(2) unconstrained generated responses**, **(3) first-token ranking**, and **(4) sensitivity to the prompt prefix**. These are different endpoints. A patch that changes first-token likelihood does not necessarily make the invented word appear in an unconstrained response.

The quoted-prefix analysis uses the prefix `The relevant term is "` and is not directly interchangeable with the unquoted Phase 2 confirmation prefix. Results and reviewed response labels are in [`../../results/phase3/`](../../results/phase3/).
