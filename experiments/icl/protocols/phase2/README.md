# Phase 2 — Activation-Patching Protocols

Machine-readable protocol records for the frozen-model activation-patching experiments. These files document analysis choices and extensions; outcome tables are under [`../../results/phase2/`](../../results/phase2/).

| File | Description |
| --- | --- |
| [`phase2_confirmation_protocol_amendment.json`](phase2_confirmation_protocol_amendment.json) | Pre-confirmation freeze of the **13-word / 26-scenario** held-out test, with a fixed assistant prefix, layer-21 residual-state intervention, and teacher-forced first-target-token endpoint. |
| [`phase2_supplementary_protocol.json`](phase2_supplementary_protocol.json) | Supplementary study plan and classification of additional mechanistic/component analyses. |

## Core distinction

The eight-word exploratory pilot used response prefixes selected from observed successful continuations. The reserved confirmation set instead used **all 26 scenarios for 13 held-out words** with the fixed prefix `The relevant term is` and a prespecified layer-21 primary intervention, avoiding success-conditioned selection of the confirmation cases.

A JSON entry such as `confirmation_model_inference_performed: false` in the *protocol amendment* describes its status **when the protocol was recorded**; it does not negate subsequently archived confirmation results. Protocol records document decisions, not measurements. Refer to [`../../results/phase2/phase2_confirmation_26cases.csv`](../../results/phase2/phase2_confirmation_26cases.csv) and the confirmation statistics for outcomes.

Layerwise probability changes are conditional on the selected target sequence/prefix and are not equivalent to natural free-generation adoption rates.
