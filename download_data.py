from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "data" / "banking77"


def main():
    dataset = load_dataset("PolyAI/banking77", cache_dir=str(ROOT / ".hf-cache"))
    dataset.save_to_disk(str(RAW_PATH))
    print(dataset)


if __name__ == "__main__":
    main()
