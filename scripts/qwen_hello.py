"""Load Qwen3.5-0.8B from Hugging Face, send it one prompt, and print the reply.

The first run downloads the model (~1.7 GB) into the Hugging Face cache
(~/.cache/huggingface/hub); later runs reuse it.

Usage:
    python scripts/qwen_hello.py
    python scripts/qwen_hello.py --prompt "Explain in-context learning in two sentences."
    python scripts/qwen_hello.py --sample          # use Qwen's recommended sampling
Requires: torch, transformers
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3.5-0.8B"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompt", default="What is the capital of France? Answer in one sentence.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--sample", action="store_true",
                        help="Sample with Qwen's recommended settings instead of greedy decoding.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed used with --sample.")
    args = parser.parse_args()

    device = pick_device()
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    print(f"Loading {MODEL_ID} on {device} ({dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    model.eval()

    # Format the prompt with the model's chat template.
    # Qwen3.5-0.8B runs in non-thinking mode by default; enable_thinking=False makes that explicit.
    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)

    gen_kwargs = dict(max_new_tokens=args.max_new_tokens)
    if args.sample:
        # Qwen3.5 model card's non-thinking settings (temperature 0.7, top_p 0.8).
        # Temperature 1.0 is too noisy for the 0.8B model and sometimes just echoes the prompt.
        torch.manual_seed(args.seed)
        gen_kwargs.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
    else:
        gen_kwargs.update(do_sample=False)

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    # Decode only the newly generated tokens (drop the prompt).
    new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    print(f"\nPrompt:   {args.prompt}")
    print(f"Response: {response}")


if __name__ == "__main__":
    main()
