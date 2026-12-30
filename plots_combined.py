"""Compare word-boosting configurations and no-prompt WER."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent
PLOT_ROOT = PROJECT_ROOT / "plots"
OUTPUT_DIR = PLOT_ROOT / "combined"

CONDITIONS = [
    "Baseline",
    "Fine-tuned",
    "Baseline + boosting",
    "Fine-tuned + boosting",
]
NO_PROMPT_CONDITIONS = [
    "Baseline (no prompt)",
    "Fine-tuned (no prompt)",
]
CONFIGURATIONS = {
    "words10_ngram2": PLOT_ROOT / "words10_ngram2_corpus" / "scores.csv",
    "words20_ngram2": PLOT_ROOT / "words20_ngram2_corpus" / "scores.csv",
    "words50_ngram3": PLOT_ROOT / "words50_ngram3_corpus" / "scores.csv",
}
NO_PROMPT_FILE = PLOT_ROOT / "no_prompt" / "scores.csv"
LINE_STYLES = {
    "words10_ngram2": ("o", "-"),
    "words20_ngram2": ("s", "--"),
    "words50_ngram3": ("^", "-."),
}
MODEL_COLORS = dict(
    zip(
        ("qwen_0.6B", "qwen_1.7B", "whisper_medium", "whisper_turbo"),
        plt.get_cmap("tab10").colors,
    )
)


def read_scores(path):
    """Read WER percentages grouped by condition and model."""
    scores = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            scores[row["condition"]][row["model"]] = float(row["wer_percent"])
    return scores


def validate_scores(scores, conditions, path):
    """Ensure every condition has scores for the same set of models."""
    missing = set(conditions) - scores.keys()
    if missing:
        raise ValueError(f"{path} is missing conditions: {', '.join(sorted(missing))}")

    model_sets = [set(scores[condition]) for condition in conditions]
    expected_models = model_sets[0]
    if not expected_models or any(models != expected_models for models in model_sets):
        raise ValueError(f"{path} must contain the same non-empty model set per condition.")
    return expected_models


def average_scores(scores, conditions):
    """Calculate the mean WER across models for each condition."""
    return {
        condition: sum(scores[condition].values()) / len(scores[condition])
        for condition in conditions
    }


def load_data():
    """Load configuration results and the shared no-prompt results."""
    configuration_scores = {}
    configuration_averages = {}

    for name, path in CONFIGURATIONS.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing scores file: {path}")
        scores = read_scores(path)
        validate_scores(scores, CONDITIONS, path)
        configuration_scores[name] = scores
        configuration_averages[name] = average_scores(scores, CONDITIONS)

    if not NO_PROMPT_FILE.is_file():
        raise FileNotFoundError(f"Missing no-prompt scores file: {NO_PROMPT_FILE}")
    no_prompt_scores = read_scores(NO_PROMPT_FILE)
    models = validate_scores(no_prompt_scores, NO_PROMPT_CONDITIONS, NO_PROMPT_FILE)
    expected_models = set(next(iter(configuration_scores.values()))["Baseline"])
    if models != expected_models:
        raise ValueError("No-prompt and boosting results must contain the same models.")

    no_prompt_averages = average_scores(no_prompt_scores, NO_PROMPT_CONDITIONS)
    return configuration_scores, configuration_averages, no_prompt_scores, no_prompt_averages


def write_scores(configuration_averages, no_prompt_averages, configuration_scores, no_prompt_scores):
    """Save the averaged and per-model values used by the plots."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with (OUTPUT_DIR / "combined_scores.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["condition", *CONFIGURATIONS, "no_prompt"])
        for condition in CONDITIONS:
            no_prompt_condition = {
                "Baseline": "Baseline (no prompt)",
                "Fine-tuned": "Fine-tuned (no prompt)",
            }.get(condition)
            no_prompt_value = (
                no_prompt_averages[no_prompt_condition]
                if no_prompt_condition
                else ""
            )
            writer.writerow(
                [
                    condition,
                    *(configuration_averages[name][condition] for name in CONFIGURATIONS),
                    no_prompt_value,
                ]
            )

    with (OUTPUT_DIR / "by_model_scores.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["model", "version", "configuration", "wer_percent"])
        for model in sorted(next(iter(configuration_scores.values()))["Baseline"]):
            writer.writerow(
                [model, "Baseline", "no_prompt", no_prompt_scores["Baseline (no prompt)"][model]]
            )
            writer.writerow(
                [
                    model,
                    "Fine-tuned",
                    "no_prompt",
                    no_prompt_scores["Fine-tuned (no prompt)"][model],
                ]
            )
            for name, scores in configuration_scores.items():
                writer.writerow(
                    [model, "Baseline", name, scores["Baseline + boosting"][model]]
                )
                writer.writerow(
                    [model, "Fine-tuned", name, scores["Fine-tuned + boosting"][model]]
                )


def save_combined_plot(configuration_averages):
    """Plot mean WER across word-boosting configurations."""
    figure, axis = plt.subplots(figsize=(8, 4.5))
    positions = range(len(CONDITIONS))

    for name, values in configuration_averages.items():
        marker, linestyle = LINE_STYLES[name]
        axis.plot(
            positions,
            [values[condition] for condition in CONDITIONS],
            marker=marker,
            linestyle=linestyle,
            label=name,
        )

    axis.set_xticks(positions, CONDITIONS)
    axis.set_xlabel("Evaluation condition")
    axis.set_ylabel("Mean WER across models (%)")
    axis.legend(fontsize=9)
    axis.grid(alpha=0.2)
    axis.tick_params(axis="x", rotation=15)
    figure.tight_layout()

    for extension in ("pdf", "png"):
        figure.savefig(OUTPUT_DIR / f"wer_combined.{extension}", bbox_inches="tight")
    plt.close(figure)


def save_version_plot(configuration_scores, no_prompt_scores, version):
    """Plot each model's WER for a baseline or fine-tuned version."""
    figure, axis = plt.subplots(figsize=(8, 4.5))
    configurations = ["no_prompt", *CONFIGURATIONS]

    for model, color in MODEL_COLORS.items():
        if model not in no_prompt_scores["Baseline (no prompt)"]:
            raise ValueError(f"No scores found for model {model}.")

        if version == "Baseline":
            wer_values = [no_prompt_scores["Baseline (no prompt)"][model]]
            wer_values.extend(
                configuration_scores[name]["Baseline + boosting"][model]
                for name in CONFIGURATIONS
            )
        else:
            wer_values = [no_prompt_scores["Fine-tuned (no prompt)"][model]]
            wer_values.extend(
                configuration_scores[name]["Fine-tuned + boosting"][model]
                for name in CONFIGURATIONS
            )

        axis.plot(
            configurations,
            wer_values,
            marker="o",
            label=model,
            color=color,
        )

    axis.set_xlabel("Prompt configuration")
    axis.set_ylabel("Word error rate (%)")
    axis.set_title(f"{version} WER by model and prompt configuration")
    axis.legend(fontsize=9)
    axis.grid(alpha=0.2)
    figure.tight_layout()

    filename = version.lower().replace("-", "_")
    for extension in ("pdf", "png"):
        figure.savefig(
            OUTPUT_DIR / f"wer_{filename}.{extension}",
            bbox_inches="tight",
        )
    plt.close(figure)


def main():
    (
        configuration_scores,
        configuration_averages,
        no_prompt_scores,
        no_prompt_averages,
    ) = load_data()
    write_scores(
        configuration_averages,
        no_prompt_averages,
        configuration_scores,
        no_prompt_scores,
    )
    save_combined_plot(configuration_averages)
    save_version_plot(configuration_scores, no_prompt_scores, "Baseline")
    save_version_plot(configuration_scores, no_prompt_scores, "Fine-tuned")
    print(f"Combined plots and scores saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
