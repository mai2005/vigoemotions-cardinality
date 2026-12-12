# Cardinality-aware emotion detection on ViGoEmotions

Code, configurations and result files for the paper's experiments on
[ViGoEmotions](https://huggingface.co/datasets/uitnlp/vigoemotions) (28 emotion labels, 1 to 5 labels per Vietnamese comment)
with a ViSoBERT encoder.

| ID | Role | What it does |
|----|------|--------------|
| M0 | Baseline | ViSoBERT + multi-label head (class-weighted BCE), no count information |
| M1 | Ablation | M0 + count head, trained jointly (`lam` = 0.1, no consistency term) |
| **M2** | **Proposed** | M1 + consistency loss between the summed emotion scores and the expected count (`lam` = 0.1, `mu` = 0.1) |
| M3 | Negative control | Weighted BCE + `mu` (sum of emotion scores - gold count)^2, `mu` = 0.1, no count head |
| M4 | Decoupled baseline | Two-stage: frozen M0 encoder, only a new count head is trained |

All five models use the same encoder, tokenizer, preprocessing, split and seeds (13, 42, 2026).
Decoders D0 to D5 (global/per-class thresholds, top-k variants) are implemented in `src/decode.py`.

## Repository layout

```
src/          model, losses, decoders, preprocessing, tokenizer, training, evaluation, two-stage (M4)
configs/      m0.yaml ... m4.yaml (seed 42; seeds 13 and 2026 are set with --seed or in the notebook)
notebooks/    M0_kaggle.ipynb ... M4_kaggle.ipynb (self-contained, used for the reported runs)
resources/    normalization rules, teencode dictionary, label dictionary
results/      m{0..4}/seed{13,42,2026}/ : metrics, predictions, tables (no checkpoints)
tests/        small checks for losses/decoders and the tokenizer
```

## Data

The corpus is **not** included, because its license forbids redistribution. Download the official splits
(16,531 train / 2,066 val / 2,067 test) from
[Hugging Face](https://huggingface.co/datasets/uitnlp/vigoemotions) or the
[authors' GitHub](https://github.com/ricardo-tran/ViGoEmotions), and place them as

```
ViGoEmotions/corpus/train.csv
ViGoEmotions/corpus/val.csv
ViGoEmotions/corpus/test.csv
```

Each CSV needs the columns `id`, `text` and `labels`, where `labels` is a Python list literal of label indices; files are read as `utf-8-sig`.

## Environment

Reported runs: Kaggle, one Tesla T4, FP32, Python 3.13, torch 2.11.0, transformers 4.57.1.

```
pip install -r requirements.txt
```

ViSoBERT's native SentencePiece tokenizer is loaded directly (`src/tokenization.py`) instead of `AutoTokenizer`,
because `AutoTokenizer` can return a converted BPE tokenizer whose segmentation differs from the SentencePiece model ViSoBERT was pretrained with.

## Reproduce

### Option A: Kaggle notebooks (what produced `results/`)

1. Create a **private** Kaggle Dataset with `train.csv`, `val.csv`, `test.csv`, `resources/patterns.json`, `resources/teencode4.txt`.
2. Open a notebook from `notebooks/`, attach the dataset, set Internet on and the accelerator to a GPU T4, then Run All.
3. Run the notebook once per seed: set `SEED` in the last code cell (the cell that launches the trainer) to 13, 42 and 2026. The `seed:` line in the YAML cell is only a default, because the trainer is always launched with `--seed SEED`.
4. M4 needs the `best.pt` of **M0 with the same seed**. Run M0 first, then attach that M0 notebook output to the M4 notebook with Add Input. The M4 notebook finds `best.pt` under `/kaggle/input` itself and stops with an error if there is none or more than one, so attach exactly one M0 run per M4 run.

The notebooks save results under `/kaggle/working/cardvigo-results/<hash>/m<k>/seed<s>/<run_id>/`. The files in `results/` were copied from there (checkpoints excluded).

Each notebook writes its `src/` and `configs/` files itself, so it does not need the rest of the repository.

### Option B: command line

```
python -m src.train    --config configs/m0.yaml --seed 42      # M0
python -m src.train    --config configs/m1.yaml --seed 42      # M1
python -m src.train    --config configs/m2.yaml --seed 42      # M2 (proposed)
python -m src.train    --config configs/m3.yaml --seed 42      # M3
python -m src.twostage --config configs/m4.yaml --seed 42      # M4 (needs results/m0/seed42/best.pt)
python -m src.evaluate --run results/m2/seed42 --config configs/m2.yaml
```

Repeat with `--seed 13` and `--seed 2026`. Runs write to `results/<model>/seed<seed>/`.
M4 loads the M0 checkpoint of the **same seed** from `results/m0/seed<seed>/best.pt`, so train M0 first. Use `--m0_checkpoint <path>` to load it from elsewhere.
These commands need a GPU in practice (the code falls back to CPU, which is far too slow). A training run also writes `best.pt`, `last.pt` (resume state, about 1.1 GB) and a `cache/` folder of preprocessed splits; none of them is tracked by git.
Tests: `python tests/test_losses_decode.py` (the tokenizer test also needs the corpus and network access).

## Results in this repository

`results/m<k>/seed<s>/` contains, for each of the 15 runs:

- `eval.json`: test metrics for every decoder, with the thresholds fitted on validation
- `run.json`: the exact configuration, epoch history and best epoch
- `colab_environment.json` (the name is historical; all runs were on Kaggle): seed, GPU, library versions and SHA-256 of the data splits and resource files
- `val_probs.npy`, `test_probs.npy`, `val_y.npy`, `test_y.npy` (and `*_q.npy` for count-head models): predictions
  from which every threshold (D1, D2, D5) and metric can be recomputed without a GPU

The per-label tables and figures that the notebooks also produce are not stored here; they can be regenerated from the files above or by re-running a notebook.

### Checkpoints

The 15 trained checkpoints (M0 to M4, seeds 13, 42 and 2026; about 390 MB each) are **not on GitHub** because of their size. They are included in the submitted `.zip` archive, with the same layout the code expects:

```
results/m<k>/seed<s>/best.pt      (k = 0..4, s = 13, 42, 2026)
```

Unzip the archive into the repository root so that these paths exist. Then `python -m src.twostage --config configs/m4.yaml --seed <s>` finds the M0 checkpoint of the same seed automatically.

Without the archive, the checkpoints can be regenerated by training the models:

1. Train M0, M1, M2 and M3 for each seed with the commands in Option B, or run the notebooks (Option A). A command-line run saves `best.pt` in `results/<model>/seed<seed>/`; a notebook run saves it in its Kaggle output folder.
2. Train M4 after M0, because it loads the M0 checkpoint of the same seed.

The configuration, seed, best epoch and SHA-256 of the data splits for every reported run are stored in `run.json` and `colab_environment.json`. The saved predictions (`*_probs.npy`, `*_y.npy`, `*_q.npy`) let you recompute every reported metric without any checkpoint.

## Attribution

- Dataset, official splits and the ViSoBERT baseline recipe: Hung et al., ViGoEmotions (EACL 2026),
  [ricardo-tran/ViGoEmotions](https://github.com/ricardo-tran/ViGoEmotions). Preprocessing rules and the training
  recipe in `src/preprocess.py` and `src/train.py` follow that release and were modified (regex precompilation, caching,
  native SentencePiece tokenization, fixed-length padding).
  The upstream repository does not state a license for its code, so the reused parts are credited here and every change is
  listed above. The dataset license in the upstream README (non-profit research and education only, no redistribution) applies to the corpus.
- Encoder: [uitnlp/visobert](https://huggingface.co/uitnlp/visobert), loaded with Hugging Face `transformers`.
- Our own work: the count head, cardinality targets and consistency loss (`src/model.py`, `src/losses.py`),
  the decoders (`src/decode.py`), the two-stage baseline (`src/twostage.py`), evaluation (`src/evaluate.py`) and the experiment protocol.
