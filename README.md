# eecs-182-project
EECS 182 Project

## BANKING77

From the project root, rerun preprocessing with the existing virtual environment.

```sh
HF_HOME=.hf-cache .venv/bin/python download_data.py
.venv/bin/python clean_data.py
```

To recreate the environment on this platform, use Python 3.14.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The [original dataset](https://huggingface.co/datasets/PolyAI/banking77) is saved
in `data/banking77`. Load the processed dataset with
`datasets.load_from_disk("data/banking77_final")`.

Each processed split has all 77 intents with equal counts. The cleaner
uses seed 42 to undersample without replacement, so exact balance reduces
the training set to 22 examples per intent. Validation contains 13 examples
per intent from the original training split. Test contains 39 examples per
intent from the original test split. Cleaning normalizes whitespace and
Unicode, removes blank queries and conflicting labels for matching text,
and deduplicates across splits. Duplicate matching also ignores case and
terminal punctuation.
