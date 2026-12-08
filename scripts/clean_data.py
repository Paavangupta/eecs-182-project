"""Clean BANKING77 and build class-balanced train/validation/test splits.

Reads data/banking77 (from scripts/download_data.py) and writes
data/banking77_final: 22 train, 13 validation and 39 test examples per intent
for all 77 intents. See the README for the cleaning rules.

Usage (from the repo root):
    python scripts/clean_data.py
"""

from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from unicodedata import normalize

from datasets import DatasetDict, load_from_disk

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED = 42
# 13 examples for each of the 77 intents gives 1,001 validation rows.
VALIDATION_PER_INTENT = 13


def clean_text(text):
    # Store readable text with consistent Unicode and whitespace.
    return " ".join(normalize("NFC", text or "").split())


def text_key(text):
    # Compare queries without differences in Unicode forms, case, or terminal punctuation.
    # This key is only used for matching. The output keeps the cleaned query text.
    return normalize("NFKC", text).casefold().rstrip("?!., ").strip()


def prepare(dataset):
    label_feature = dataset["train"].features["label"]
    labels = range(label_feature.num_classes)
    # Check both source splits for conflicting labels before keeping any copy.
    # If the same key has multiple labels, every copy is excluded below.
    labels_by_text = defaultdict(set)
    for split in dataset.values():
        for row in split:
            key = text_key(clean_text(row["text"]))
            if key:
                labels_by_text[key].add(row["label"])

    # Give the official holdout priority when a query occurs in both splits.
    seen = set()
    cleaned = {}
    for name in ("test", "train"):
        split = dataset[name].map(lambda row: {"text": clean_text(row["text"])})
        indices = defaultdict(list)
        for index, row in enumerate(split):
            key = text_key(row["text"])
            # Skip blank keys, queries already kept, and queries with conflicting labels.
            if key and key not in seen and len(labels_by_text[key]) == 1:
                indices[row["label"]].append(index)
                seen.add(key)
        cleaned[name] = (split, indices)
        counts = [len(indices[label]) for label in labels]
        print(f"{name}: {len(split) - sum(counts)} rows removed during cleaning; "
              f"{min(counts)}–{max(counts)} examples per intent before balancing")

    rng = Random(SEED)
    train, train_groups = cleaned["train"]
    test, test_groups = cleaned["test"]
    # Use the smallest class in each source split as the cap for equal counts.
    # Reserve validation rows from the original training split before applying its cap.
    train_per_intent = min(len(train_groups[label]) for label in labels) - VALIDATION_PER_INTENT
    test_per_intent = min(len(test_groups[label]) for label in labels)
    if train_per_intent < 1 or test_per_intent < 1:
        raise ValueError("Insufficient clean examples to populate all intents in each split.")

    training, validation, testing = [], [], []
    for label in labels:
        # Shuffle each class with the fixed seed, then take disjoint slices.
        # Test examples are sampled without replacement from the official holdout.
        rng.shuffle(train_groups[label])
        validation.extend(train_groups[label][:VALIDATION_PER_INTENT])
        training.extend(train_groups[label][VALIDATION_PER_INTENT:
                                           VALIDATION_PER_INTENT + train_per_intent])
        testing.extend(rng.sample(test_groups[label], test_per_intent))

    result = DatasetDict()
    output_seen = set()
    for name, source, indices, target in (
        ("train", train, training, train_per_intent),
        ("validation", train, validation, VALIDATION_PER_INTENT),
        ("test", test, testing, test_per_intent),
    ):
        # Mix intents in the output and verify balance and uniqueness before saving.
        rng.shuffle(indices)
        split = source.select(indices)
        counts = Counter(split["label"])
        keys = {text_key(text) for text in split["text"]}
        if counts != dict.fromkeys(labels, target):
            raise ValueError(f"Unbalanced intent counts in {name}.")
        if "" in keys or len(keys) != len(split) or keys & output_seen:
            raise ValueError(f"Blank or repeated queries in {name}.")
        output_seen.update(keys)
        result[name] = split
        print(f"{name}: {len(split)} rows, {target} per intent")
    return result


def main():
    dataset = load_from_disk(str(DATA_DIR / "banking77"))
    result = prepare(dataset)
    result.save_to_disk(str(DATA_DIR / "banking77_final"))


if __name__ == "__main__":
    main()
