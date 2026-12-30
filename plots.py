# AI generated code for plots

# === GENERATE PLOTS ===

"""Calculate WER from evaluation CSVs and save comparison plots."""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
from scripts.normalize_text import normalize_text

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ALIASES = {
    "model": "model model_name model_id asr_model checkpoint",
    "unit": (
        "sample_id lecture lecture_id file filename file_name audio_file "
        "audio_path id utterance_id segment_id"
    ),
    "s": "s sub substitutions substitution",
    "d": "d del deletions deletion",
    "i": "i ins insertions insertion",
    "n": "n ref_words num_ref_words reference_words reference_word_count n_ref",
    "h": "h hits correct",
    "wer": "wer word_error_rate wer_percent wer_pct",
    "ref": "reference ref reference_text ground_truth",
    "hyp": "hypothesis hyp prediction transcription predicted_text",
}

CONDITIONS = [
    "Baseline",
    "Fine-tuned",
    "Baseline + boosting",
    "Fine-tuned + boosting",
]
COLORS = ["#496584", "#008673", "#bc6916", "#805598"]


def normalize_header(header):
    """Normalize a CSV header so it can be matched against ALIASES."""
    return re.sub(r"[^a-z0-9]+", "_", header.lower()).strip("_")


def model_name(path, source, row):
    """Get a model identifier from a CSV column, parent folder, or file name."""
    if source == "column":
        return row.get("model")
    if source == "parent":
        return path.parent.name

    name = path.stem
    for suffix in ("_word_boosting_predictions", "_predictions"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return re.sub(r"_epoch\d+$", "", name)


def read_rows(path):
    """Yield recognized CSV fields and their source line numbers."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        header_line = file.readline()
        file.seek(0)
        delimiter = max(",;\t", key=header_line.count)
        reader = csv.DictReader(file, delimiter=delimiter)

        headers = {normalize_header(name): name for name in reader.fieldnames or []}
        columns = {
            name: next(
                (headers[alias] for alias in aliases.split() if alias in headers),
                None,
            )
            for name, aliases in ALIASES.items()
        }

        for line_number, source_row in enumerate(reader, start=2):
            row = {}
            for name, column in columns.items():
                value = source_row.get(column) if column else None
                if value is not None:
                    row[name] = value.strip()
            yield row, line_number


def score_row(row, scale, average):
    """Return edit count and reference-word count for one CSV row."""
    if all(name in row for name in ("s", "d", "i")) and ("n" in row or "h" in row):
        substitutions, deletions, insertions = (int(row[name]) for name in ("s", "d", "i"))
        reference_words = (
            int(row["n"])
            if "n" in row
            else int(row["h"]) + substitutions + deletions
        )
        remaining_words = reference_words - substitutions - deletions
        if min(substitutions, deletions, insertions, remaining_words) < 0:
            raise ValueError("invalid edit counts")
        return substitutions + deletions + insertions, reference_words

    if "ref" in row and "hyp" in row:
        from jiwer import process_words

        reference = normalize_text(row["ref"])
        hypothesis = normalize_text(row["hyp"])
        result = process_words(reference, hypothesis)
        edits = result.substitutions + result.deletions + result.insertions
        return edits, len(reference.split())

    if "wer" in row:
        wer = row["wer"]
        if not wer.endswith("%") and scale is None:
            raise ValueError("Specify --scale percent or --scale fraction for numeric WER")

        rate = float(wer.rstrip("%"))
        if wer.endswith("%") or scale == "percent":
            rate /= 100
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("invalid WER")
        if average == "corpus" and "n" not in row:
            raise ValueError(
                "Corpus WER needs reference lengths or counts. "
                "For one overall WER per model use --average reported"
            )

        reference_words = int(row["n"]) if "n" in row else 1
        return rate * reference_words, reference_words

    raise ValueError("Expected edit counts, aligned transcript pairs, or WER. Check ALIASES.")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Project root containing outputs (defaults to this script directory)",
    )
    parser.add_argument("--words", type=int, help="Word-boosting vocabulary size")
    parser.add_argument("--ngram", type=int, help="Word-boosting n-gram size")
    parser.add_argument("--glob", default="**/*.csv", help="Pattern relative to each evaluation folder")
    parser.add_argument("--inspect", action="store_true", help="List input files and headers only")
    parser.add_argument("--scale", choices=("fraction", "percent"))
    parser.add_argument(
        "--average",
        choices=("corpus", "macro", "reported"),
        default="corpus",
        help="Pooled edits/reference words, mean row WER, or one overall WER row",
    )
    parser.add_argument("--model-from", choices=("column", "parent", "stem"), default="stem")
    parser.add_argument("--unit-from", choices=("column", "stem"), default="column")
    args = parser.parse_args()

    if (args.words is None) != (args.ngram is None):
        parser.error("Specify both --words and --ngram, or omit both for no-prompt plots.")

    args.no_prompt = args.words is None
    return args


def load_scores(args):
    """Read all selected CSVs and return scores grouped by model and condition."""
    outputs = args.root / "outputs"
    folders = [
        outputs / "baseline_evaluation",
        outputs / "training_evaluation",
    ]
    if not args.no_prompt:
        boosting = outputs / f"word_boosting_words{args.words}_ngram{args.ngram}"
        folders.extend(
            [
                boosting / "baseline_word_boosting_evaluation",
                boosting / "training_word_boosting_evaluation",
            ]
        )

    groups = defaultdict(dict)
    for condition, folder in enumerate(folders):
        paths = sorted(folder.glob(args.glob))
        if not paths:
            print(f"No matches: {folder}")

        for path in paths:
            with path.open(encoding="utf-8-sig") as file:
                header = file.readline().strip()
            print(f"{path}: {header}" if args.inspect else f"Reading {path}")

            if args.inspect:
                continue

            for row, line_number in read_rows(path):
                try:
                    model = model_name(path, args.model_from, row)
                    if not model:
                        raise ValueError("Missing model. Try --model-from parent or stem")

                    unit = path.stem if args.unit_from == "stem" else row.get("unit", "")
                    if unit in groups[model, condition]:
                        raise ValueError("Duplicate or missing unit ID. Check --glob and ALIASES")

                    edits, reference_words = score_row(row, args.scale, args.average)
                    if reference_words <= 0:
                        raise ValueError("Expected positive reference length")
                    groups[model, condition][unit] = (edits, reference_words)
                except ValueError as error:
                    raise SystemExit(f"{path} line {line_number}: {error}") from error

    return groups


def calculate_scores(groups, average, condition_labels):
    """Calculate WER percentages and verify matched evaluation units."""
    if not groups:
        raise SystemExit("No data. Run with --inspect to check the input files.")

    scores = {}
    for (model, condition), rows in groups.items():
        if average == "reported" and len(rows) != 1:
            raise SystemExit(f"{model}: expected one row per condition")
        if not next(iter(rows)):
            print(f"Warning: no unit ID for {model}, {condition_labels[condition]}")

        if average == "corpus":
            edits = sum(edit_count for edit_count, _ in rows.values())
            reference_words = sum(word_count for _, word_count in rows.values())
            wer = edits / reference_words
        else:
            wer = mean(edits / words for edits, words in rows.values())
        scores[model, condition] = 100 * wer

    reference_units = {
        unit: words
        for unit, (_, words) in next(iter(groups.values())).items()
    }
    for key, rows in groups.items():
        units = {unit: words for unit, (_, words) in rows.items()}
        if units != reference_units:
            raise SystemExit(
                f"Unequal evaluation IDs or reference lengths at {key}. "
                "Check matched test data."
            )

    return scores


def write_scores(output_dir, groups, scores, condition_labels):
    """Write the WER summary table."""
    path = output_dir / "scores.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["model", "condition", "rows", "wer_percent", "reduction_vs_baseline_pp"]
        )
        for (model, condition), wer in sorted(scores.items()):
            baseline = scores.get((model, 0))
            reduction = baseline - wer if baseline is not None else ""
            writer.writerow(
                [model, condition_labels[condition], len(groups[model, condition]), wer, reduction]
            )


def plot_scores(output_dir, scores, condition_labels):
    """Save WER and baseline-reduction plots in PDF and PNG formats."""
    for show_reduction in (False, True):
        values = {}
        for (model, condition), wer in scores.items():
            if show_reduction and (condition == 0 or (model, 0) not in scores):
                continue
            values[model, condition] = (
                scores[model, 0] - wer if show_reduction else wer
            )
        if not values:
            continue

        conditions = sorted({condition for _, condition in values})
        models = sorted({model for model, _ in values})
        figure, axis = plt.subplots(
            figsize=(7, 1.6 + len(models) * max(0.55, len(conditions) * 0.26)),
            layout="constrained",
        )
        bar_height = 0.83 / len(conditions)

        for position, condition in enumerate(conditions):
            label_used = False
            for model_index, model in enumerate(models):
                y = model_index + (position - (len(conditions) - 1) / 2) * bar_height
                if (model, condition) not in values:
                    axis.text(0, y, "  n/a", va="center", fontsize=8)
                    continue

                bars = axis.barh(
                    y,
                    values[model, condition],
                    height=bar_height * 0.88,
                    color=COLORS[condition],
                    label=None if label_used else condition_labels[condition],
                )
                axis.bar_label(
                    bars,
                    fmt="%+.2f" if show_reduction else "%.2f",
                    padding=3,
                    fontsize=8,
                )
                label_used = True

        axis.set_yticks(range(len(models)), models, fontsize=9)
        axis.invert_yaxis()
        axis.set_xlabel(
            "WER reduction from baseline (percentage points)"
            if show_reduction
            else "Word error rate (%)"
        )
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dedede")
        axis.axvline(0, color="#555555", linewidth=0.8)
        axis.margins(x=0.23, y=0.04)
        axis.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            ncol=2,
            frameon=False,
            fontsize=8,
        )

        name = "reduction" if show_reduction else "wer"
        for extension in ("pdf", "png"):
            figure.savefig(
                output_dir / f"{name}.{extension}",
                dpi=300,
                bbox_inches="tight",
            )
        plt.close(figure)


def main():
    args = parse_args()
    groups = load_scores(args)
    if args.inspect:
        return

    condition_labels = (
        ["Baseline (no prompt)", "Fine-tuned (no prompt)"]
        if args.no_prompt
        else CONDITIONS
    )
    scores = calculate_scores(groups, args.average, condition_labels)

    output_name = (
        "no_prompt"
        if args.no_prompt
        else f"words{args.words}_ngram{args.ngram}_{args.average}"
    )
    output_dir = args.root / "plots" / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    write_scores(output_dir, groups, scores, condition_labels)
    plot_scores(output_dir, scores, condition_labels)
    print(output_dir)


if __name__ == "__main__":
    main()
