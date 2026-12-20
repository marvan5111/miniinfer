#!/usr/bin/env python3
"""Compare miniinfer's logits with the Hugging Face transformers implementation of the same model.

Step 1 (engine):   miniinfer logits --model DIR --prompt "..." --out engine_logits.json [--quant q8]
Step 2 (this file): python tools/compare_hf.py --model DIR --engine engine_logits.json

The Hugging Face model runs in float32, so for bf16 checkpoints the only difference is accumulation order.
Use --min-cos 0.99 --max-diff 1.0 when checking a --quant q8 dump (int8 weights are expected to differ a little).

--reference-json lets you compare against a saved logits file instead of loading transformers (used by the tests).
"""
import argparse
import json
import sys

import numpy as np


def hf_logits(model_dir, ids):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor([ids]))
    return out.logits[0].numpy().astype(np.float32)


def hf_token_ids(model_dir, prompt):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    return tok(prompt)["input_ids"]


def compare(engine, ref, min_cos, max_diff):
    """engine, ref: arrays [positions, vocab]. Returns (rows, ok)."""
    assert engine.shape == ref.shape, f"shape mismatch: engine {engine.shape} vs reference {ref.shape}"
    rows, ok = [], True
    for p in range(engine.shape[0]):
        a, b = engine[p].astype(np.float64), ref[p].astype(np.float64)
        diff = np.abs(a - b)
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        top5_a, top5_b = set(np.argsort(-a)[:5]), set(np.argsort(-b)[:5])
        row = dict(pos=p, max_diff=float(diff.max()), mean_diff=float(diff.mean()), cos=cos,
                   same_top1=int(np.argmax(a)) == int(np.argmax(b)), top5_overlap=len(top5_a & top5_b))
        rows.append(row)
        if row["max_diff"] > max_diff or cos < min_cos:
            ok = False
    return rows, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="model folder (for Hugging Face)")
    ap.add_argument("--engine", required=True, help="JSON written by `miniinfer logits`")
    ap.add_argument("--reference-json", help="use logits from this JSON ({'logits': [[...]]}) instead of Hugging Face")
    ap.add_argument("--max-diff", type=float, default=0.05)
    ap.add_argument("--min-cos", type=float, default=0.9999)
    args = ap.parse_args()

    eng = json.load(open(args.engine))
    ids = eng["ids"]
    engine = np.array(eng["logits"], dtype=np.float32)

    if args.reference_json:
        ref = np.array(json.load(open(args.reference_json))["logits"], dtype=np.float32)
    else:
        if not args.model:
            sys.exit("--model is required unless --reference-json is given")
        if eng.get("prompt"):
            hf_ids = hf_token_ids(args.model, eng["prompt"])
            same = hf_ids == ids
            print(f"tokenizer: engine ids {'MATCH' if same else 'DIFFER FROM'} Hugging Face ids ({len(ids)} tokens)")
            if not same:
                print(f"  engine: {ids}\n  hf:     {hf_ids}")
        ref = hf_logits(args.model, ids)

    rows, ok = compare(engine, ref, args.min_cos, args.max_diff)
    print(f"engine quant={eng.get('quant')} kernel={eng.get('int8_kernel')}  positions={len(rows)}  vocab={engine.shape[1]}")
    print(f"{'pos':>3} {'max|diff|':>10} {'mean|diff|':>11} {'cosine':>9} {'top1 same':>10} {'top5 overlap':>13}")
    for r in rows:
        print(f"{r['pos']:>3} {r['max_diff']:>10.5f} {r['mean_diff']:>11.6f} {r['cos']:>9.6f} {str(r['same_top1']):>10} {r['top5_overlap']:>10}/5")
    worst = max(r["max_diff"] for r in rows)
    agree = sum(r["same_top1"] for r in rows)
    print(f"worst max|diff| {worst:.5f} (limit {args.max_diff}), lowest cosine {min(r['cos'] for r in rows):.6f} (limit {args.min_cos}), "
          f"top-1 agrees at {agree}/{len(rows)} positions")
    print("VERDICT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
