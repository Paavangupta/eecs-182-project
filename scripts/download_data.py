"""Download the original BANKING77 dataset from the Hugging Face Hub.

Saves every split to data/banking77 (and caches the download in .hf-cache).

Usage (from the repo root):
    python scripts/download_data.py
"""

from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "banking77"


def main():
    dataset = load_dataset("PolyAI/banking77", cache_dir=str(ROOT / ".hf-cache"))
    dataset.save_to_disk(str(RAW_PATH))
    print(dataset)


if __name__ == "__main__":
    main()
