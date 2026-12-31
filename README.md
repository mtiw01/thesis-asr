# Domain Adaptation for Automatic Speech Recognition in Academic Lecture Speech

This is the code repository for my bachelor's thesis. It contains the experiments and scripts used to compare Whisper and Qwen3-ASR on the M3AV academic lecture dataset. The main question I investigated was whether fine-tuning and vocabulary prompting improve recognition when a model has to transcribe domain-specific lecture speech.

The experiments compare four setups:

- baseline ASR models;
- fine-tuned ASR models;
- baseline ASR models with vocabulary prompting; and
- fine-tuned ASR models with vocabulary prompting.

The prompting vocabulary comes from OCR text extracted from the lecture slides. I used Word Error Rate (WER) to measure transcript quality and compared substitutions, deletions, and insertions across the configurations.

The Python project is located in [`thesis-asr/`](thesis-asr/). Run the commands below from that directory unless a command explicitly says otherwise:

```powershell
cd thesis-asr
```

## Models

| Model                  | `CHOSEN_MODEL` | `SIZE`   |
| ---------------------- | ---------------- | ---------- |
| Whisper Medium         | `whisper`      | `medium` |
| Whisper Large-v3-Turbo | `whisper`      | `turbo`  |
| Qwen3-ASR 0.6B         | `qwen`         | `0.6B`   |
| Qwen3-ASR 1.7B         | `qwen`         | `1.7B`   |

Baseline and fine-tuned results for these models are included in `outputs/`. The source scripts can reproduce the experiments when the M3AV data and model checkpoints are available.

## Environment setup

### Requirements

- Python 3.11
- FFmpeg
- CUDA for Qwen3-ASR fine-tuning and recommended for fine-tuned inference
- the NLTK `stopwords` corpus

Whisper can run on a CPU, but fine-tuning is very slow without a GPU. The experiments were mainly performed on a GPU node.

Using `uv` keeps the environment consistent with the lock file:

```powershell
python -m pip install uv
uv sync
```

The dependency versions are recorded in [`pyproject.toml`](thesis-asr/pyproject.toml) and [`uv.lock`](thesis-asr/uv.lock).

Check FFmpeg and download the NLTK stopwords:

```powershell
ffmpeg -version
uv run python -c "import nltk; nltk.download('stopwords')"
```

To activate the environment manually instead of using `uv run`:

```powershell
.venv\Scripts\Activate.ps1
```

## M3AV dataset

The project uses the [M3AV dataset](https://huggingface.co/datasets/CHHHH/M3AV_v1.0), which contains academic lecture recordings, reference transcripts, and OCR text from lecture slides.

The dataset is distributed as one archive for transcripts and OCR results and nine archive parts for audio.

### Download

The following download commands use Bash.

To create the directories and download the transcripts and OCR archive, use the following commands:

```bash
mkdir -p data/raw/m3av data/processed/m3av_dataset

curl -fL "https://huggingface.co/datasets/CHHHH/M3AV_v1.0/resolve/main/dataset_v1.0_noaudio.tar.gz?download=true" \
  -o data/raw/m3av/dataset_v1.0_noaudio.tar.gz
```

To download all nine audio archive parts, do the following:

```bash
mkdir -p data/raw/m3av/dataset_v1.0_onlyaudio_tar_gz

for n in {00..08}; do
  curl -fL \
    "https://huggingface.co/datasets/CHHHH/M3AV_v1.0/resolve/main/dataset_v1.0_onlyaudio_tar_gz/dataset_v1.0_onlyaudio.tar.gz.${n}?download=true" \
    -o "data/raw/m3av/dataset_v1.0_onlyaudio_tar_gz/dataset_v1.0_onlyaudio.tar.gz.${n}"
done
```

To download the official split definitions, use the command:

```bash
curl -fL "https://raw.githubusercontent.com/Jack-ZC8/M3AV-dataset/main/download/set_split.json" \
  -o data/processed/m3av_dataset/set_split.json
```

### Extract

To extract the transcripts and OCR results, use the following command:

```bash
tar -xzf data/raw/m3av/dataset_v1.0_noaudio.tar.gz \
  -C data/processed/m3av_dataset
```

To combine and extract the audio archive parts, do the following:

```bash
cat data/raw/m3av/dataset_v1.0_onlyaudio_tar_gz/dataset_v1.0_onlyaudio.tar.gz.{00..08} \
  > data/raw/m3av/dataset_v1.0_onlyaudio.tar.gz

tar -xzf data/raw/m3av/dataset_v1.0_onlyaudio.tar.gz \
  -C data/processed/m3av_dataset
```

The extracted data should contain roughly this structure:

```text
data/processed/m3av_dataset/
├── set_split.json
├── dataset_v1.0_noaudio/
│   └── <video_id>/
│       ├── speech/
│       │   └── final+timestamps.json
│       └── ocr/
│           └── ocr_result.json
└── dataset_v1.0_onlyaudio/
    └── <video_id>.flac
```

## Preparing the data

To prepare the data, Run these scripts from `thesis-asr/` in order:

```powershell
uv run python scripts/dataset_inspection.py
uv run python scripts/build_manifest.py
uv run python scripts/create_segments.py
```

The inspection script summarizes the data, the manifest script creates CSV files for the train, development, and test splits, and the segmentation script extracts 16 kHz mono WAV segments. The generated data is stored in:

```text
data/
├── manifests/
│   ├── m3av_train_manifest.csv
│   ├── m3av_dev_manifest.csv
│   └── m3av_test_manifest.csv
└── processed/m3av_dataset/segments/
    ├── train/
    ├── dev/
    └── test/
```

Existing non-empty audio segments are skipped when the segmentation script is rerun. Segmentation failures are written to `preparation_errors.csv` inside the corresponding split directory. For the rest of the code to work,  `preparation_errors.csv` needs to stay empty and all segmentation needs to work.

To find segments longer than 30 seconds in the train and development splits:

```powershell
uv run python scripts/check_audio_length.py
```

## Running the experiments

The scripts use constants near the top of each file for model names, file paths, and experiment settings. Adjust these constants before starting an experiment.

### Baseline transcription

Set `CHOSEN_MODEL` and `SIZE` in `scripts/baseline_inference.py`, then run:

```powershell
uv run python scripts/baseline_inference.py
```

Predictions are written to `outputs/baseline_evaluation/`.

### Fine-tuning

Whisper and Qwen3-ASR use separate training scripts. The main training settings used in the experiments were:

| Parameter             | Value |
| --------------------- | ----- |
| Batch size            | 8     |
| Gradient accumulation | 8     |
| Learning rate         | 2e-5  |
| Epochs per run        | 1     |
| Label smoothing       | 0.1   |
| Random seed           | 42    |
| Training subset       | 100%  |

For Whisper, select the model size in `scripts/whisper_training.py`:

```powershell
uv run python scripts/whisper_training.py
uv run python scripts/whisper_training_checkpoint.py
```

The first script creates `epoch1.pt`. The checkpoint script starts from the latest checkpoint and trains an additional epoch, producing `epoch2.pt`. Whisper checkpoints and training plots are saved under `outputs/training/whisper_<SIZE>/`.

Qwen3-ASR fine-tuning uses CUDA and mixed precision:

```powershell
uv run python scripts/qwen_training.py
uv run python scripts/qwen_training_checkpoint.py
```

The Qwen checkpoints are Hugging Face model directories containing both the model and the processor.

### Transcribing with a fine-tuned model

Set `CHOSEN_MODEL`, `SIZE`, and `MODEL_NAME` in `scripts/finetuned_inference.py`. For example:

```python
CHOSEN_MODEL = "whisper"
SIZE = "turbo"
MODEL_NAME = "epoch2"
```

Then run:

```powershell
uv run python scripts/finetuned_inference.py
```

Predictions are stored in `outputs/training_evaluation/`.

## Vocabulary prompting

The prompting vocabulary comes from OCR text in the M3AV dataset. The scripts use YAKE to extract likely lecture-specific terms for each test lecture.

The configurations used in the thesis were:

| Maximum candidates | Maximum n-gram size | Vocabulary file                         |
| ------------------ | ------------------- | --------------------------------------- |
| 10                 | 2                   | `data/vocabulary_words10_ngram2.json` |
| 20                 | 2                   | `data/vocabulary_words20_ngram2.json` |
| 50                 | 3                   | `data/vocabulary_words50_ngram3.json` |

Set `MAX_CANDIDATES` and `MAX_NGRAM_SIZE` in `scripts/extract_vocabulary.py`. For example:

```python
MAX_CANDIDATES = 20
MAX_NGRAM_SIZE = 2
```

Run:

```powershell
uv run python scripts/extract_vocabulary.py
```

Repeat the extraction for all three configurations.

Note: If you want to use different vocabulary list, please change the code of the vocabulary prompting scripts

### Baseline models with vocabulary prompting

Before running the script, check the selected vocabulary file and output directory in`scripts/baseline_word_boosting_inference.py`.

```powershell
uv run python scripts/baseline_word_boosting_inference.py
```

### Fine-tuned models with vocabulary prompting

Set the checkpoint name and vocabulary settings in `scripts/training_word_boosting_inference.py`, then run:

```powershell
uv run python scripts/training_word_boosting_inference.py
```

Predictions are organized under `outputs/word_boosting_words<WORDS>_ngram<NGRAM>/`. 

Output directory and file can be changed inside `scripts/training_word_boosting_inference.py`.

## Evaluation

WER is the number of substitutions, deletions, and insertions needed to turn a prediction into the reference transcription, divided by the number of words in the reference. Before scoring, the scripts normalize text `scripts/normalize_text.py`. The evaluation uses `jiwer`.

Set `CHOSEN_MODEL`, `SIZE`, and `INFERENCE_TYPE` in `scripts/evaluation.py`:

| Experiment                | `INFERENCE_TYPE`         |
| ------------------------- | -------------------------- |
| Baseline                  | `baseline`               |
| Fine-tuned                | `training`               |
| Baseline with prompting   | `baseline_word_boosting` |
| Fine-tuned with prompting | `training_word_boosting` |

```powershell
uv run python scripts/evaluation.py
```

For comparison across configurations, set `WORDS`, `NGRAM`, and `REMOVE_STOPWORDS` in `scripts/compare_evaluations.py`, for example:

```python
WORDS = 20
NGRAM = 2
REMOVE_STOPWORDS = False
```

Then run:

```powershell
uv run python scripts/compare_evaluations.py
```

This creates overall comparisons, pairwise comparisons, error frequency tables, and persistent recognition-error lists under `outputs/comparisons/`.

## Generating plots

The plotting scripts turn the saved prediction and evaluation CSV files into charts for the thesis. Run these commands from `thesis-asr/`.

Generate the no-prompt comparison:

```powershell
uv run python plots.py
```

Plots and source scores are saved under `plots/no_prompt/`.

Generate plots for a prompting configuration:

```powershell
uv run python plots.py --words 10 --ngram 2
uv run python plots.py --words 20 --ngram 2
uv run python plots.py --words 50 --ngram 3
```

Both options are required when prompting is included. There is no separate no-prompt boosting run because disabling prompting is equivalent to the corresponding baseline or fine-tuned setup.

After creating the three prompting plots, combine them:

```powershell
uv run python plots_combined.py
```

The combined charts and source scores are written to `plots/combined/`, including
an overall model-averaged comparison and separate per-model baseline and
fine-tuned comparisons.

To compare substitution, deletion, and insertion counts without prompting:

```powershell
uv run python plots_error_analysis.py
```

The error-count changes are saved under `plots/error_analysis/`.

## Reproducibility notes

The repository includes `uv.lock` so that the Python environment can be restored more reliably. The experiment scripts set the random seed to 42 for PyTorch and CUDA and disable sampling during generation.

Hardware, CUDA and PyTorch versions, and underlying model revisions can still produce small differences. Deterministic algorithms are not enabled globally, so exact bit-for-bit reproducibility cannot be guaranteed.

When repeating an experiment, make sure the model size, checkpoint name, vocabulary configuration, input manifest, and output directory remain consistent throughout the workflow.

## Known limitations

- `baseline_word_boosting_inference.py` currently processes only the first ten test entries with `.head(10)`. This restriction should be removed for a complete test-set run. But keep it to check the code runs before running the full test-set.
- The word-prompting output directories must match the directories used by `evaluation.py`.
- The vocabulary constants in the two prompting inference scripts should be checked before each run, especially when switching between the 10/2, 20/2, and 50/3 configurations.

## Resources

- [M3AV Dataset](https://huggingface.co/datasets/CHHHH/M3AV_v1.0)
- [M3AV GitHub Repository](https://github.com/Jack-ZC8/M3AV-dataset)
- [OpenAI Whisper](https://github.com/openai/whisper)
- [Qwen3-ASR 0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf)
- [Qwen3-ASR 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf)

## License

The source code in this thesis project is licensed under the [MIT License](thesis-asr/LICENSE). The M3AV dataset, pretrained models, and third-party libraries remain subject to their respective licenses.
