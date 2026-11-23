SEED = 42

TRAIN_VOCAB = "data/processed/train_words.csv"
TEST_VOCAB = "data/processed/test_words.csv"

CONDITIONS = {
    "low_freq_low_div": {
        "exposures": 4,
        "diversity": "low",
    },
    "low_freq_high_div": {
        "exposures": 4,
        "diversity": "high",
    },
    "high_freq_low_div": {
        "exposures": 16,
        "diversity": "low",
    },
    "high_freq_high_div": {
        "exposures": 16,
        "diversity": "high",
    },
}
