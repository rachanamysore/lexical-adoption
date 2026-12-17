# Early Project Scripts

These are the first scripts of the project. They build the shared invented-word vocabulary from WinoDict and set out the LoRA exposure design. Run them from the **repository root**: their paths, such as `data/raw` and `data/processed`, are relative to it.

The later experiment code lives in each track: `experiments/icl/code_notebooks/`, `experiments/lora/scripts/` and `experiments/comparison/scripts/`.

| Script | What it does | Reads | Writes |
|---|---|---|---|
| `build_vocabulary.py` | Collects invented-word/meaning pairs from the ten WinoDict variant files (five Winograd, five WinoGrande) and selects a part-of-speech-balanced vocabulary of 128 words (35 nouns, 35 verbs, 35 adjectives, 23 adverbs). Seed 42. | `data/raw/*_prob*_of_5.csv` | `data/processed/vocabulary_128.csv` |
| `split_vocabulary.py` | Splits the vocabulary into 112 training words and 16 test words (4 per part of speech). Seed 42. | `data/processed/vocabulary_128.csv` | `data/processed/train_words.csv`, `data/processed/test_words.csv` |
| `experiment_config.py` | Shared constants: seed, vocabulary paths, and the four LoRA conditions (4 or 16 exposures × low or high diversity). | n/a | n/a (imported) |
| `generate_exposures.py` | Loads the vocabulary and reports word counts by part of speech; a setup check before exposure generation. | `data/processed/vocabulary_128.csv` | console output only |
| `create_sample_exposures.py` | Writes a hand-written example exposure set for one word (*pircabard* = "eager") to illustrate the format. | `data/processed/train_words.csv` | `data/exposures/sample_pircabard.jsonl` |
| `test_exposure_generation.py` | Prints one adjective's definition and WinoDict sentence as a sanity check. | `data/processed/train_words.csv` | console output only |

## Run order

```bash
python scripts/build_vocabulary.py
python scripts/split_vocabulary.py
```

The other scripts are optional checks.

## How the tracks use this output

- **LoRA:** exposure candidates in `experiments/lora/data/datasets/exposures/experiment_candidates.jsonl` cover 111 words, all drawn from `train_words.csv`. 90 of them are used in the LoRA evaluation and in the matched comparison. Full exposure generation and review were done with the scripts in `experiments/lora/scripts/`.
- **ICL:** the 40-word ICL vocabulary was selected separately, directly from WinoDict, in `experiments/icl/code_notebooks/01_ICL_Behavioral_Experiments.ipynb`. Five of its words also appear in `vocabulary_128.csv`.

Requirements: Python 3 standard library only.
