"""In-context learning experiment: Qwen3.5-0.8B on BANKING77 intent classification.

For each nested example set from scripts/make_icl_sets.py (k = 0, 5, ..., 500),
the k labelled train examples are placed in the prompt and the frozen model
classifies every test query. The script records accuracy per k, then writes a
table and plots of accuracy against the number of in-context examples
(uniform and log x-axis, drawn by scripts/plot_icl_results.py).

Prompt design. Choices were compared on the validation split, never on test:
  * The system message lists all 77 intents, so even k = 0 is a well-posed
    77-way choice and the model never has to guess label wording.
  * Each in-context example is a user turn (the customer message) followed by
    an assistant turn (its intent). The real query is then the final user
    turn, so the model answers in exactly the same format it was shown. On
    validation this beat listing all examples in one message
    (--format single) by 9 points at k = 500 (79.5% vs 70.2%, 400 queries).
  * Intents use their original dataset names ("card_arrival"). On the full
    validation split these beat readable names ("card arrival",
    --label-style readable) by 1.4-1.6 points at k = 100 and k = 500.
  * Non-thinking mode (the default for this model) is used, with an empty
    <think></think> block, as the chat template expects.
  * Decoding is constrained to the 77 intent strings, through a token trie
    with greedy choice at each branch. Every answer is a valid intent, and
    no query is lost to formatting errors.

Efficiency: for a given k, the prompt up to the test query is identical for
every query. It is encoded once into the KV/recurrent cache. After each query,
the cache is rolled back: attention layers are cropped, and linear-attention
(Gated DeltaNet) states are restored from a snapshot.

Usage (from the repo root):
    python scripts/icl_experiment.py                      # full test set, all k
    python scripts/icl_experiment.py --split validation   # tune on validation
    python scripts/icl_experiment.py --limit 300 --sizes 0 25 100
    python scripts/icl_experiment.py --plot-only          # redraw table and plots from saved results
Finished k values are saved as they complete, so an interrupted run resumes.
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicLayer, LinearAttentionCacheLayerMixin

from plot_icl_results import make_plots

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "Qwen/Qwen3.5-0.8B"
QUERY_PLACEHOLDER = "@@QUERY@@"


# ---------------------------------------------------------------- prompt ----

def readable(name):
    """'Refund_not_showing_up' -> 'refund not showing up'; 'reverted_card_payment?' -> 'reverted card payment'."""
    return name.lower().replace("_", " ").rstrip("?").strip()


def system_prompt(intents):
    listing = "\n".join(f"- {intent}" for intent in intents)
    return (
        "You are an intent classifier for a bank's customer-support chat. "
        "Each user message is a customer query. Reply with the single intent from the list below "
        "that best describes the query. Copy the intent exactly as written in the list and reply "
        "with nothing else.\n\n"
        f"Intents:\n{listing}"
    )


def build_prompt(tokenizer, intents, demos, fmt="chat"):
    """Return (prefix, lead, suffix): the rendered chat split around the test query.

    fmt="chat":   each example is its own user/assistant turn pair (default).
    fmt="single": all examples are listed inside one user message as "Query:/Intent:" lines.
    `lead` is whitespace that belongs before the query, kept with the query so the
    prefix and the query tokenize exactly as they would together.
    """
    messages = [{"role": "system", "content": system_prompt(intents)}]
    if fmt == "chat":
        for text, intent in demos:
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": intent})
        messages.append({"role": "user", "content": QUERY_PLACEHOLDER})
    elif fmt == "single":
        examples = "".join(f"Query: {text}\nIntent: {intent}\n\n" for text, intent in demos)
        body = f"Labelled examples:\n\n{examples}" if demos else ""
        messages.append({"role": "user", "content": f"{body}Classify this query.\nQuery: {QUERY_PLACEHOLDER}"})
    else:
        raise ValueError(f"unknown prompt format {fmt!r}")
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prefix, suffix = rendered.split(QUERY_PLACEHOLDER)
    stripped = prefix.rstrip(" ")
    return stripped, prefix[len(stripped):], suffix


# -------------------------------------------------- constrained decoding ----

class LabelTrie:
    """Token trie over all intent strings, each terminated by the end-of-turn token."""

    def __init__(self, sequences):
        self.root = {"children": {}, "labels": set()}
        for label, tokens in enumerate(sequences):
            node = self.root
            node["labels"].add(label)
            for token in tokens:
                node = node["children"].setdefault(token, {"children": {}, "labels": set()})
                node["labels"].add(label)


@torch.no_grad()
def constrained_greedy(model, cache, logits, trie, device):
    """Walk the trie, choosing the highest-scoring allowed token wherever intents diverge.

    Tokens with only one allowed continuation are queued and fed in one forward pass
    at the next branch point. Decoding stops once a single intent remains.
    """
    node, pending = trie.root, []
    while len(node["labels"]) > 1:
        children = node["children"]
        if len(children) == 1:
            token, node = next(iter(children.items()))
            pending.append(token)
            continue
        if pending:
            out = model(input_ids=torch.tensor([pending], device=device), past_key_values=cache, use_cache=True)
            logits, pending = out.logits[0, -1], []
        allowed = list(children)
        token = allowed[int(torch.argmax(logits[allowed]))]
        node = children[token]
        pending.append(token)
    return next(iter(node["labels"]))


# ----------------------------------------------------- cache management ----

@torch.no_grad()
def prefill(model, ids, device, chunk_size):
    """Encode the shared prompt prefix in chunks and return (cache, last-token logits)."""
    cache, logits = None, None
    for start in range(0, len(ids), chunk_size):
        chunk = torch.tensor([ids[start:start + chunk_size]], device=device)
        out = model(input_ids=chunk, past_key_values=cache, use_cache=True)
        cache, logits = out.past_key_values, out.logits[0, -1]
    return cache, logits


class CacheSnapshot:
    """Remembers the cache state after the prefix so it can be restored after every query."""

    def __init__(self, cache):
        self.cache = cache
        self.attention_lengths = {}
        self.linear_states = {}
        for i, layer in enumerate(cache.layers):
            if isinstance(layer, DynamicLayer):
                self.attention_lengths[i] = layer.get_seq_length()
            if isinstance(layer, LinearAttentionCacheLayerMixin):
                self.linear_states[i] = (
                    {s: t.clone() for s, t in layer.conv_states.items() if t is not None},
                    {s: t.clone() for s, t in layer.recurrent_states.items() if t is not None},
                )

    def restore(self):
        for i, length in self.attention_lengths.items():
            layer = self.cache.layers[i]
            extra = layer.get_seq_length() - length
            if extra > 0:
                layer.keys = layer.keys[..., :length, :]
                layer.values = layer.values[..., :length, :]
        for i, (conv, recurrent) in self.linear_states.items():
            layer = self.cache.layers[i]
            for s, t in conv.items():
                layer.conv_states[s].copy_(t)
            for s, t in recurrent.items():
                layer.recurrent_states[s].copy_(t)


# ------------------------------------------------------------ experiment ----

def display_path(path):
    """Path relative to the repo root when possible, otherwise absolute."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def pick_device(requested):
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def check_tokenization(tokenizer, prefix, lead, suffix, queries, label_tokens, end_id, intents):
    """Encoding the prefix, query and answer separately must match encoding them jointly."""
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    for query in queries:
        for intent, tokens in list(zip(intents, label_tokens))[::7]:
            joint = tokenizer(prefix + lead + query + suffix + intent + "<|im_end|>", add_special_tokens=False)["input_ids"]
            split = prefix_ids + tokenizer(lead + query + suffix, add_special_tokens=False)["input_ids"] + tokens
            if joint != split:
                raise RuntimeError(f"Tokenization boundary mismatch for query {query!r} / intent {intent!r}")
    assert all(t[-1] == end_id for t in label_tokens)


def run_size(k, model, tokenizer, device, intents, demos, test_rows, trie, label_tokens, end_id, chunk_size,
             out_path, fmt):
    prefix, lead, suffix = build_prompt(tokenizer, intents, demos, fmt)
    check_tokenization(tokenizer, prefix, lead, suffix, [r["text"] for r in test_rows[:3]], label_tokens, end_id, intents)
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]

    start = time.time()
    cache, _ = prefill(model, prefix_ids, device, chunk_size)
    snapshot = CacheSnapshot(cache)

    correct = 0
    with open(out_path, "w") as f:
        for n, row in enumerate(test_rows, 1):
            ids = tokenizer(lead + row["text"] + suffix, add_special_tokens=False)["input_ids"]
            with torch.no_grad():
                out = model(input_ids=torch.tensor([ids], device=device), past_key_values=cache, use_cache=True)
            pred = constrained_greedy(model, cache, out.logits[0, -1], trie, device)
            snapshot.restore()
            correct += pred == row["label"]
            f.write(json.dumps({"index": row["index"], "text": row["text"], "label": row["label"],
                                "pred": pred, "correct": pred == row["label"]}) + "\n")
            if n % 250 == 0 or n == len(test_rows):
                rate = n / (time.time() - start)
                print(f"  k={k:>3}  {n:>5}/{len(test_rows)}  acc={correct / n:.4f}  ({rate:.1f} queries/s)", flush=True)

    return {"k": k, "prompt_tokens": len(prefix_ids), "correct": correct, "total": len(test_rows),
            "accuracy": correct / len(test_rows), "seconds": round(time.time() - start, 1)}


def write_outputs(out_dir, results, split, model_id):
    results = sorted(results, key=lambda r: r["k"])
    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["k", "intents_in_context", "prompt_tokens", "correct", "total", "accuracy", "seconds"])
        writer.writeheader()
        writer.writerows(results)

    lines = [f"# ICL accuracy: {model_id} on BANKING77 ({split}, {results[0]['total']} queries, 77 intents)", "",
             "| In-context examples | Intents in context | Prompt tokens | Correct | Accuracy |",
             "|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['k']} | {r['intents_in_context']} | {r['prompt_tokens']:,} | {r['correct']:,} / {r['total']:,} "
              f"| {100 * r['accuracy']:.1f}% |" for r in results]
    lines += ["", f"Chance level (uniform over 77 intents): {100 / 77:.1f}%"]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    for path in make_plots(out_dir, results, split, model_id):
        print(f"Saved plot to {display_path(path)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--data", default=str(ROOT / "data" / "banking77_final"))
    parser.add_argument("--sets", default=str(ROOT / "data" / "icl_sets" / "banking77_icl_sets.json"))
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument("--sizes", type=int, nargs="*", help="Subset of k values to run (default: all in the sets file).")
    parser.add_argument("--limit", type=int, help="Evaluate a fixed random subset of this many queries.")
    parser.add_argument("--out", help="Output directory (default: results/icl_<model>_<split>[_<format>][_<label-style>][_limitN]).")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--chunk-size", type=int, default=2048, help="Prefill chunk length in tokens.")
    parser.add_argument("--format", default="chat", choices=["chat", "single"],
                        help="chat: one user/assistant turn pair per example; single: all examples in one message.")
    parser.add_argument("--label-style", default="raw", choices=["raw", "readable"],
                        help="raw: original dataset names like 'card_arrival'; readable: 'card arrival'.")
    parser.add_argument("--plot-only", action="store_true", help="Rebuild table and plot from saved results.")
    args = parser.parse_args()

    tag = f"icl_{args.model.split('/')[-1].lower()}_{args.split}"
    tag += "" if args.format == "chat" else f"_{args.format}"
    tag += "" if args.label_style == "raw" else f"_{args.label_style}"
    tag += f"_limit{args.limit}" if args.limit else ""
    out_dir = Path(args.out) if args.out else ROOT / "results" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_from_disk(args.data)
    names = data["train"].features["label"].names
    intents = [readable(n) for n in names] if args.label_style == "readable" else list(names)
    assert len(set(intents)) == len(names), "readable intent names collide"

    sets = json.loads(Path(args.sets).read_text())
    sizes = args.sizes if args.sizes else sets["sizes"]
    train = data["train"]

    test = data[args.split]
    test_rows = [{"index": i, "text": t, "label": l} for i, (t, l) in enumerate(zip(test["text"], test["label"]))]
    if args.limit:
        test_rows = random.Random(0).sample(test_rows, args.limit)

    summary_path = out_dir / "summary.json"
    done = {r["k"]: r for r in json.loads(summary_path.read_text())} if summary_path.exists() else {}
    if args.plot_only:
        write_outputs(out_dir, list(done.values()), args.split, args.model)
        return

    device = pick_device(args.device)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    print(f"Loading {args.model} on {device} ({dtype}); {len(test_rows)} {args.split} queries; k = {sizes}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    label_tokens = [tokenizer(intent, add_special_tokens=False)["input_ids"] + [end_id] for intent in intents]
    trie = LabelTrie(label_tokens)

    # Save the exact prompt layout (here for k = 5) so the run can be inspected later.
    prefix, lead, suffix = build_prompt(
        tokenizer, intents, [(train[i]["text"], intents[train[i]["label"]]) for i in sets["sets"]["5"]], args.format)
    example_prompt = prefix + lead + "<test query>" + suffix + "<predicted intent><|im_end|>"
    (out_dir / "config.json").write_text(json.dumps({
        "model": args.model, "split": args.split, "limit": args.limit, "sizes": sizes,
        "format": args.format, "label_style": args.label_style,
        "sets_file": display_path(Path(args.sets)), "dtype": str(dtype), "device": device,
        "example_prompt_k5": example_prompt,
    }, indent=1) + "\n")

    for k in sizes:
        pred_path = out_dir / f"predictions_k{k}.jsonl"
        if k in done and pred_path.exists() and sum(1 for _ in open(pred_path)) == len(test_rows):
            print(f"k={k}: already done (accuracy {done[k]['accuracy']:.4f}), skipping")
            continue
        demo_ids = sets["sets"][str(k)]
        demos = [(train[i]["text"], intents[train[i]["label"]]) for i in demo_ids]
        result = run_size(k, model, tokenizer, device, intents, demos, test_rows, trie, label_tokens, end_id,
                          args.chunk_size, pred_path, args.format)
        result["intents_in_context"] = len({train[i]["label"] for i in demo_ids})
        done[k] = result
        summary_path.write_text(json.dumps(sorted(done.values(), key=lambda r: r["k"]), indent=1) + "\n")
        if device == "mps":
            torch.mps.empty_cache()

    write_outputs(out_dir, [done[k] for k in sorted(done) if k in sizes], args.split, args.model)


if __name__ == "__main__":
    main()
