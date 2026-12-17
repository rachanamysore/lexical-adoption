# Shared Data

Source data and the initial vocabulary used across the project. Each track's own datasets and results are under `experiments/<track>/data/`.

```
data/
├── raw/          WinoDict source files (unchanged)
├── processed/    vocabulary built from raw/ by scripts/build_vocabulary.py and scripts/split_vocabulary.py
└── exposures/    one hand-written example exposure file
```

## `raw/`: WinoDict

From **WinoDict** (Eisenschlos et al., 2023), which rewrites Winograd-style and WinoGrande items by replacing a key English word with an invented word while keeping that word's dictionary definition.

| Files | Contents |
|---|---|
| `winograd_prob1_of_5.csv` … `winograd_prob5_of_5.csv` | 180 Winograd items each, with a different invented form per file |
| `winogrande_prob1_of_5.csv` … `winogrande_prob5_of_5.csv` | 316 WinoGrande items each, with a different invented form per file |
| `winograd_unchanged.csv`, `winogrande_unchanged.csv` | The same items with the original English word |

Columns: `id`, `lemma` (real word), `fake_lemma` (invented word), `pos`, `tag`, `pronoun`, `definition`, `sentence`, `option1`, `option2`, `label`.

## `processed/`: vocabulary

| File | Rows | Contents |
|---|---|---|
| `vocabulary_128.csv` | 128 | 35 nouns, 35 verbs, 35 adjectives, 23 adverbs, each with invented form, real word, definition, source sentence and source file |
| `train_words.csv` | 112 | Training split (31 nouns, 31 verbs, 31 adjectives, 19 adverbs) |
| `test_words.csv` | 16 | Held-out split (4 per part of speech) |

Columns: `fake_lemma`, `lemma`, `pos`, `definition`, `sentence`, `source_file`, `source_id`.

The LoRA track and the matched comparison use words from `train_words.csv`. The ICL track selected its own 40 words from WinoDict, in `experiments/icl/code_notebooks/01_ICL_Behavioral_Experiments.ipynb`.

## `exposures/`

`sample_pircabard.jsonl` holds four example exposure sentences for *pircabard* ("eager"), showing the record format (`word`, `meaning`, `pos`, `context`, `sentence`). An identical copy is in `experiments/lora/data/datasets/exposures/`.

## Reference

Eisenschlos, J. M., Cole, J. R., Liu, F., & Cohen, W. W. (2023). WinoDict: Probing language models for in-context word acquisition. *EACL 2023*.
