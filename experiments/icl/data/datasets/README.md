# ICL Exposure Datasets

These JSON files contain invented-word definitions, exposure demonstrations, and held-out evaluation scenarios used to construct prompts for frozen-Qwen ICL experiments. They are **inputs**, not model predictions.

| File | Purpose |
| --- | --- |
| [`lexical_adoption_main_40_COMPLETE.json`](lexical_adoption_main_40_COMPLETE.json) | Original main experimental dataset covering the 40 invented words and early exposure conditions. |
| [`lexical_adoption_main_40_6exposures.json`](lexical_adoption_main_40_6exposures.json) | Six-demonstration condition used in the main exposure study. |
| [`lexical_adoption_main_40_12unique_REVISED.json`](lexical_adoption_main_40_12unique_REVISED.json) | Reconstructed/reviewed twelve-*distinct*-demonstration condition; the first six demonstrations are preserved from the six-exposure set. |
| [`lexical_adoption_main_40_12repeated.json`](lexical_adoption_main_40_12repeated.json) | Twelve presentations formed by repeating the original six demonstrations; a supplementary diversity/repetition condition. |

## Study design

The main behavioral series examines exposure levels **k = 0, 1, 3, 6, 12** for the same 40 words and held-out scenarios. Corresponding six- and twelve-unique conditions use matched words, scenarios, and seed values; the twelve-unique histories extend the original six examples.

**Provenance qualification:** The twelve-exposure inputs were reconstructed from surviving experiment materials; structural checks do not establish byte-for-byte identity to missing historical artifacts. The repeated-exposure condition must be interpreted with its **supplementary reconstructed-prompt evaluation**, not silently substituted into the original-function series.

See [`../original_results/`](../original_results/) for the original-function outputs and [`../supplementary_results/`](../supplementary_results/) for the separate comparison.
