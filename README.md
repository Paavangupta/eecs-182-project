# In-Context Learning vs. Fine-Tuning on BANKING77

EECS 182 course project. We compare in-context learning (ICL) and parameter-efficient
fine-tuning (LoRA), alone and combined, for 77-way intent classification on
[BANKING77](https://huggingface.co/datasets/PolyAI/banking77) with
[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), as a function of how many
labelled examples are available.

## Repository layout

```
.
├── scripts/
│   ├── download_data.py      # 1. download BANKING77 to data/banking77
│   ├── clean_data.py         # 2. clean + class-balance -> data/banking77_final
│   ├── make_icl_sets.py      # 3. nested, class-balanced in-context example sets
│   ├── icl_experiment.py     # 4. ICL sweep with the frozen model (k = 0 ... 500)
│   └── plot_icl_results.py   #    tables and plots for the ICL sweep
├── notebooks/
│   └── lora_hybrid_experiments.ipynb   # LoRA, hybrid and control experiments (Colab GPU)
├── data/
│   └── icl_sets/banking77_icl_sets.json   # the example ordering shared by every experiment
├── results/
│   ├── icl_qwen3.5-0.8b_test/            # ICL sweep: predictions, table, plots
│   └── lora_hybrid_qwen3.5-0.8b_test/    # LoRA / hybrid / extra experiments, seeds 42-44
│       └── report/last/                  # paper tables (results.md, extras.md) and figures
├── docs/
│   └── project_proposal.pdf
└── requirements.txt
```

`data/banking77*`, `.hf-cache/` and `artifacts/` are not tracked: the data is
rebuilt by the scripts, and the adapter weights are too large for git (see
[Artifacts](#artifacts)).

## Data

`scripts/clean_data.py` produces splits in which every one of the 77 intents has
the same number of examples:

| Split | Per intent | Rows | Source |
|---|---:|---:|---|
| train | 22 | 1,694 | original train split |
| validation | 13 | 1,001 | original train split (disjoint from train) |
| test | 39 | 3,003 | original test split |

Cleaning normalizes whitespace and Unicode, removes blank queries and queries
that appear with conflicting labels, and deduplicates within and across splits
(ignoring case and terminal punctuation). Balancing undersamples without
replacement with seed 42.

`scripts/make_icl_sets.py` fixes one class-balanced round-robin ordering of the
train split. The first N examples of this ordering are used both as ICL
demonstrations and as LoRA training data, so "N examples" means the same examples
in every experiment.

## Experiments

**ICL** (`scripts/icl_experiment.py`). The frozen model sees the list of all 77
intents in the system prompt, then k demonstrations as user/assistant turns, then
the query. Decoding is constrained to the 77 intent strings. Prompt choices were
tuned on the validation split only.

**LoRA and hybrid** (`notebooks/lora_hybrid_experiments.ipynb`, run on a Colab L4,
seeds 42, 43 and 44). For each N in 8, 16, 32, 64, 77, 154, 308, 616, 1232:

- **LoRA only:** train a rank-8 adapter on the first N examples and evaluate with
  no demonstrations.
- **Matched ICL:** the base model with the same first N examples as demonstrations.
- **Hybrid:** each adapter evaluated with 8–77 demonstrations drawn from a pool
  that no adapter was trained on.
- **Fixed total:** a budget of 154 examples split between training and context.
- **Controls from peer review:** adapters trained with demonstrations in the
  prompt, a coverage control (64 examples from only 16 intents), and early
  stopping using dense validation.

## Results

Test accuracy (3,003 queries). LoRA and matched ICL are means over 3 seeds.

| Labelled examples N | 8 | 16 | 32 | 64 | 77 | 154 | 308 | 616 | 1232 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Matched ICL (%) | 54.7 | 54.6 | 56.1 | 54.3 | 57.9 | 67.2 | 75.3 | 79.0 | 82.9 |
| LoRA only (%) | 47.7 | 52.8 | 60.1 | 64.4 | 67.0 | 72.4 | 77.6 | 81.5 | 86.5 |

The zero-shot base model scores 48.9%. ICL helps more with 16 or fewer
examples, and LoRA is ahead from 32 examples on. Adding demonstrations to
adapters trained without them lowers accuracy (by about 2–5 points at N = 154
and 308), while adapters trained with demonstrations in the prompt gain up to
about 3 points from them.

Full tables:

- ICL sweep, k = 0 … 500, seed 42: [`results/icl_qwen3.5-0.8b_test/results.md`](results/icl_qwen3.5-0.8b_test/results.md)
- LoRA, hybrid, fixed total and matched ICL: [`report/last/results.md`](results/lora_hybrid_qwen3.5-0.8b_test/report/last/results.md)
- Extra experiments: [`report/last/extras.md`](results/lora_hybrid_qwen3.5-0.8b_test/report/last/extras.md)

| | |
|---|---|
| ![Accuracy vs. examples](results/lora_hybrid_qwen3.5-0.8b_test/report/last/accuracy_vs_examples.png) | ![Hybrid heatmap](results/lora_hybrid_qwen3.5-0.8b_test/report/last/hybrid_heatmap.png) |

## Reproducing

### Local: data and ICL

Python 3.14 (any recent version should work):

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt

HF_HOME=.hf-cache .venv/bin/python scripts/download_data.py
.venv/bin/python scripts/clean_data.py
.venv/bin/python scripts/make_icl_sets.py          # rewrites data/icl_sets/ (already committed)
.venv/bin/python scripts/icl_experiment.py         # full ICL sweep on test
.venv/bin/python scripts/icl_experiment.py --plot-only   # redraw tables and plots only
```

The committed ICL run used Apple MPS in bfloat16. Run
`python scripts/icl_experiment.py --help` for all options, such as `--split validation`
and `--sizes`.

> **iCloud note:** if the repo is on an iCloud-synced folder (e.g. Desktop),
> create the virtual environment outside it. iCloud can hide the `.pth` files a
> venv depends on.

### GPU: LoRA and hybrid

Open `notebooks/lora_hybrid_experiments.ipynb` in Google Colab with a GPU runtime
(the full run takes about 7 hours on an L4). The notebook is self-contained: it
rebuilds the data splits from pinned dataset and model revisions, checks them
against the committed ICL run, installs what it needs, and saves one zip per
finished step to Google Drive, so an interrupted session resumes where it stopped.
The first cell of the notebook explains configuration and resuming.

## Artifacts

The trained LoRA adapters (`adapter_model.safetensors`, about 21 MB each, every
seed and N, plus the `demo_trained`, `coverage` and `dense_validation` variants)
are kept locally in `artifacts/banking77_zips/` (about 1.3 GB, git-ignored). That
folder has exactly the layout the notebook writes to Drive, so to reuse the trained
adapters, upload it to `MyDrive/eecs182/banking77_zips/` and run the notebook;
finished steps are skipped. Everything in those zips except the weights (curves,
metadata, predictions) is already in `results/lora_hybrid_qwen3.5-0.8b_test/`.

To share the adapters, upload the folder to Google Drive or a Hugging Face model
repository rather than committing it.

## References

- Garg et al., *What Can Transformers Learn In-Context? A Case Study of Simple
  Function Classes*, NeurIPS 2022. [arXiv:2208.01066](https://arxiv.org/abs/2208.01066),
  [code](https://github.com/dtsip/in-context-learning)
- Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders*, 2020
  (BANKING77). [arXiv:2003.04807](https://arxiv.org/abs/2003.04807)
