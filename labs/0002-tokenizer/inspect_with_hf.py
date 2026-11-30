#!/usr/bin/env python3
"""Inspect a real Hugging Face tokenizer (optional Lab 0002 stretch).

Install once:
    py -3 -m pip install transformers sentencepiece

Run (first use downloads tokenizer files, not model weights):
    py -3 labs/0002-tokenizer/inspect_with_hf.py --model gpt2 --text "Hello 🙂"

For an instruct model with a chat template, try:
    py -3 labs/0002-tokenizer/inspect_with_hf.py --model Qwen/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import sys


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Print real tokenizer tokens, ids, and bytes")
    p.add_argument("--model", default="gpt2")
    p.add_argument("--text", default="Hello 🙂")
    args = p.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    print(f"model: {args.model}")
    print(f"class: {type(tok).__name__}; fast={tok.is_fast}; vocab_size={tok.vocab_size}")
    print(f"special tokens: {tok.all_special_tokens}")

    ids = tok.encode(args.text, add_special_tokens=False)
    tokens = tok.convert_ids_to_tokens(ids)
    print(f"\ntext: {args.text!r}")
    print(f"token count: {len(ids)}; UTF-8 bytes: {len(args.text.encode('utf-8'))}")
    for i, (token_id, token) in enumerate(zip(ids, tokens)):
        extra = ""
        if hasattr(tok, "byte_decoder"):
            try:
                raw = bytes(tok.byte_decoder[ch] for ch in token)
                extra = f"  bytes={raw!r}"
            except (KeyError, TypeError):
                pass
        print(f"  {i:2d}  id={token_id:6d}  token={token!r}{extra}")
    print(f"decoded: {tok.decode(ids)!r}")

    # Modern tokenizers inherit apply_chat_template even when no template is
    # configured (GPT-2 is the classic example), so hasattr() is not enough.
    if getattr(tok, "chat_template", None):
        messages = [
            {"role": "system", "content": "You are a patient teacher."},
            {"role": "user", "content": "What is a token?"},
        ]
        try:
            formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            templated_ids = tok.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )
        except ValueError as exc:
            print(f"\nChat template could not be rendered: {exc}")
        else:
            print("\nchat template (rendered):")
            print(formatted)
            print(f"template token count: {len(templated_ids)}")
            print(f"first template ids: {templated_ids[:20]}")
    else:
        print("\nThis tokenizer has no configured chat template.")


if __name__ == "__main__":
    main()
