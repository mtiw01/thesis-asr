# Code written with AI to help analyse results
import pandas as pd
from normalize_text import normalize_text



# === SELECT FILE ===

# replace name to get other files results
file_path = (
    "outputs/word_boosting_words50_ngram3/"
    "training_word_boosting_evaluation/"
    "whisper_turbo_epoch2_word_boosting_predictions.csv"
)

# === FILE SELECTION COMPLETED ===



df = pd.read_csv(file_path, keep_default_na=False)

# Select rows with empty predictions
empty_rows = df[
    df["prediction"].str.strip() == ""
]

# Normalize their reference transcripts
references = empty_rows["reference"].apply(normalize_text)

# Count the words in each reference
word_counts = references.str.split().str.len()

# Sum all reference words
empty_prediction_deletions = word_counts.sum()

print("Empty predictions:", len(empty_rows))
print("Deletions from empty predictions:", empty_prediction_deletions)

total_deletions = 308372

remaining_deletions = (
    total_deletions - empty_prediction_deletions
)

print("Remaining Deletions:", remaining_deletions)



# =========================================================================



prediction_lengths = (
    df["prediction"]
    .str.split()
    .str.len()
)

single_token_predictions = df[
    prediction_lengths == 1
]

print("Single-Token predictions:", len(single_token_predictions))


# =========================================================================


reference_lengths = (
    df["reference"]
    .apply(normalize_text)
    .str.split()
    .str.len()
)

incomplete_predictions = df[
    (prediction_lengths == 1) &
    (reference_lengths > 1)
]

print(len(incomplete_predictions))