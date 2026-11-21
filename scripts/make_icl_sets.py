"""Build nested in-context example sets from the cleaned BANKING77 train split.

The sets have sizes 0, 5, 10, 25, 50, 75, 100, 200, 300, 400, 500, and each set
contains every example of the previous set plus enough new examples to reach its
size. All sets are prefixes of one fixed ordering of train examples.

The ordering is class-balanced round-robin: in each round every intent
contributes one unused example, with intents in a freshly shuffled order. This
covers as many distinct intents as possible at every size:
k <= 77 has k different intents, and k >= 77 has every intent at least
floor(k / 77) times. A purely random ordering would leave many intents
without any example even at k = 100.

Usage (from the repo root):
    python scripts/make_icl_sets.py
Writes data/icl_sets/banking77_icl_sets.json.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from datasets import load_from_disk

ROOT = Path(__file__).resolve().parent.parent
SIZES = [0, 5, 10, 25, 50, 75, 100, 200, 300, 400, 500]


def balanced_order(labels, seed):
    """Return train indices ordered so that every prefix is as class-balanced as possible."""
    rng = Random(seed)
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    for label in sorted(groups):
        rng.shuffle(groups[label])

    order = []
    for round_index in range(max(len(g) for g in groups.values())):
        intents = sorted(groups)
        rng.shuffle(intents)
        order.extend(groups[label][round_index] for label in intents if round_index < len(groups[label]))
    return order


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=str(ROOT / "data" / "banking77_final"))
    parser.add_argument("--out", default=str(ROOT / "data" / "icl_sets" / "banking77_icl_sets.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = load_from_disk(args.data)["train"]
    names = train.features["label"].names
    labels = train["label"]
    texts = train["text"]

    order = balanced_order(labels, args.seed)
    if max(SIZES) > len(order):
        raise ValueError(f"Largest set ({max(SIZES)}) exceeds the {len(order)} train examples.")
    order = order[: max(SIZES)]

    sets = {str(size): order[:size] for size in SIZES}

    # Check the nesting, uniqueness and balance guarantees before writing.
    for previous, size in zip(SIZES, SIZES[1:]):
        assert sets[str(size)][:previous] == sets[str(previous)], "sets are not nested"
    assert len(set(order)) == len(order), "duplicate example in ordering"
    for size in SIZES[1:]:
        counts = Counter(labels[i] for i in sets[str(size)])
        assert len(counts) == min(size, len(names)), f"set {size} misses intents it could cover"
        assert max(counts.values()) - min(counts.values()) <= 1, f"set {size} is not balanced"

    payload = {
        "description": "Nested in-context example sets for BANKING77. sets[k] lists row indices "
                       "into the train split of data/banking77_final. Each set is a prefix of "
                       "'order', so it contains every smaller set.",
        "source": str(Path(args.data).resolve().relative_to(ROOT)),
        "split": "train",
        "seed": args.seed,
        "sizes": SIZES,
        "order": order,
        "sets": sets,
        "examples": [
            {"position": pos, "index": i, "text": texts[i], "label": labels[i], "label_name": names[labels[i]]}
            for pos, i in enumerate(order)
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")

    print(f"Wrote {out.relative_to(ROOT)}")
    print(f"{'size':>5}  {'intents covered':>15}  {'examples per intent':>19}")
    for size in SIZES:
        counts = Counter(labels[i] for i in sets[str(size)])
        spread = f"{min(counts.values())}-{max(counts.values())}" if counts else "-"
        print(f"{size:>5}  {len(counts):>15}  {spread:>19}")


if __name__ == "__main__":
    main()
