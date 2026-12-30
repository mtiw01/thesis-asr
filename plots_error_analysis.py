"""Plot changes in substitution, deletion, and insertion counts after fine-tuning."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from jiwer import process_words

from scripts.normalize_text import normalize_text


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "plots" / "error_analysis"
MODELS = {
    "qwen_0.6B": "Qwen3-ASR 0.6B",
    "qwen_1.7B": "Qwen3-ASR 1.7B",
    "whisper_medium": "Whisper Medium",
    "whisper_turbo": "Whisper Turbo",
}
ERROR_TYPES = ("Substitutions", "Deletions", "Insertions")
COLORS = ("#496584", "#008673", "#bc6916")


def read_predictions(path):
    """Read normalized references and predictions keyed by evaluation unit."""
    predictions = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            sample_id = row["sample_id"]
            if sample_id in predictions:
                raise ValueError(f"Duplicate sample ID {sample_id!r} in {path}")
            predictions[sample_id] = (
                normalize_text(row["reference"] or ""),
                normalize_text(row["prediction"] or ""),
            )
    return predictions


def error_counts(model):
    """Return baseline and fine-tuned edit counts for one model."""
    outputs = PROJECT_ROOT / "outputs"
    baseline_path = outputs / "baseline_evaluation" / f"{model}_predictions.csv"
    finetuned_path = outputs / "training_evaluation" / f"{model}_epoch2_predictions.csv"
    baseline = read_predictions(baseline_path)
    finetuned = read_predictions(finetuned_path)

    if baseline.keys() != finetuned.keys():
        raise ValueError(f"Baseline and fine-tuned evaluation IDs differ for {model}.")

    ids = list(baseline)
    references = [baseline[sample_id][0] for sample_id in ids]
    if any(
        baseline[sample_id][0] != finetuned[sample_id][0]
        for sample_id in ids
    ):
        raise ValueError(f"Baseline and fine-tuned references differ for {model}.")

    baseline_result = process_words(
        references,
        [baseline[sample_id][1] for sample_id in ids],
    )
    finetuned_result = process_words(
        references,
        [finetuned[sample_id][1] for sample_id in ids],
    )

    return tuple(
        after - before
        for before, after in zip(
            (
                baseline_result.substitutions,
                baseline_result.deletions,
                baseline_result.insertions,
            ),
            (
                finetuned_result.substitutions,
                finetuned_result.deletions,
                finetuned_result.insertions,
            ),
        )
    )


def write_counts(changes):
    """Write the plotted count differences to CSV."""
    path = OUTPUT_DIR / "error_count_changes.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", *ERROR_TYPES])
        for model, values in changes.items():
            writer.writerow([MODELS[model], *values])


def save_plot(changes):
    """Save a grouped diverging bar chart of error-count changes."""
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    group_positions = list(range(len(changes)))
    bar_height = 0.22

    for error_index, (error_type, color) in enumerate(zip(ERROR_TYPES, COLORS)):
        offset = (error_index - 1) * bar_height
        values = [changes[model][error_index] for model in changes]
        bars = axis.barh(
            [position + offset for position in group_positions],
            values,
            height=bar_height * 0.9,
            color=color,
            label=error_type,
        )
        axis.bar_label(
            bars,
            labels=[f"{value:+,}" for value in values],
            padding=4,
            fontsize=8,
        )

    axis.set_yticks(
        group_positions,
        [MODELS[model] for model in changes],
    )
    axis.invert_yaxis()
    axis.axvline(0, color="#333333", linewidth=0.8)
    axis.set_xlabel("Change in error count (fine-tuned − baseline)")
    # axis.set_title("Error-type changes after fine-tuning without prompts")
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)

    for extension in ("pdf", "png"):
        figure.savefig(
            OUTPUT_DIR / f"error_count_changes.{extension}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    changes = {model: error_counts(model) for model in MODELS}
    write_counts(changes)
    save_plot(changes)
    print(f"Error-analysis plots and counts saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
