#!/usr/bin/env python3
"""A small terminal chat client for the miniinfer server (standard library only).

  python tools/chat.py --url http://localhost:8080 [--system "You are helpful."] [--max-tokens 200]

Type a message and press Enter; an empty line quits. The whole conversation is sent each turn, and the server reuses
the cached start of it, so later turns only pay for the new text. Prints the number of streamed pieces per second.
"""
import argparse
import json
import sys
import time
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--system", default=None)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    messages = [{"role": "system", "content": args.system}] if args.system else []
    while True:
        try:
            line = input("you> ").strip()
        except EOFError:
            break
        if not line:
            break
        messages.append({"role": "user", "content": line})
        body = json.dumps({"messages": messages, "max_tokens": args.max_tokens, "temperature": args.temperature,
                           "stream": True, "stream_options": {"include_usage": True}}).encode()
        req = urllib.request.Request(args.url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
        reply, pieces, usage, t0 = "", 0, None, time.time()
        print("bot> ", end="", flush=True)
        try:
            with urllib.request.urlopen(req) as r:
                for raw in r:
                    raw = raw.decode().strip()
                    if not raw.startswith("data: ") or raw == "data: [DONE]":
                        continue
                    ev = json.loads(raw[6:])
                    if "usage" in ev:
                        usage = ev["usage"]
                    for c in ev.get("choices", []):
                        piece = c.get("delta", {}).get("content")
                        if piece:
                            reply += piece
                            pieces += 1
                            print(piece, end="", flush=True)
        except urllib.error.HTTPError as e:
            print(f"\nerror {e.code}: {e.read().decode()}")
            messages.pop()
            continue
        dt = time.time() - t0
        cached = usage["prompt_tokens_details"]["cached_tokens"] if usage else "?"
        print(f"\n     [{pieces} pieces in {dt:.1f}s = {pieces / dt:.1f}/s, prompt reused {cached} tokens]\n")
        messages.append({"role": "assistant", "content": reply})
    return 0


if __name__ == "__main__":
    sys.exit(main())
