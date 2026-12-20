#!/usr/bin/env python3
"""Check that miniinfer's chat template gives the same token ids as Hugging Face's `apply_chat_template`.

  miniinfer chat-ids --model DIR --messages messages.json > engine_ids.json
  python tools/check_template.py --model DIR --messages messages.json --engine engine_ids.json

messages.json is a list like [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}].
Include a system message: some models (Qwen2.5, SmolLM2) add a default one when none is given, which this engine does not.
"""
import argparse
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--messages", required=True)
    ap.add_argument("--engine", required=True, help="JSON list of ids printed by `miniinfer chat-ids`")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    messages = json.load(open(args.messages))
    engine = json.load(open(args.engine))
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    hf = tok(text, add_special_tokens=False)["input_ids"]
    print("Hugging Face prompt text:")
    print(repr(text))
    print(f"engine ids: {len(engine)} tokens, Hugging Face ids: {len(hf)} tokens")
    if engine == hf:
        print("VERDICT: PASS (identical ids)")
        return 0
    n = next((i for i, (a, b) in enumerate(zip(engine, hf)) if a != b), min(len(engine), len(hf)))
    print(f"first difference at token {n}")
    print("  engine:", tok.decode(engine[max(0, n - 3): n + 6]).__repr__())
    print("  hf:    ", tok.decode(hf[max(0, n - 3): n + 6]).__repr__())
    print("VERDICT: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
