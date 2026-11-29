# 01 — First run

Goal: get the engine producing text *today*, and measure it. Everything in Phase 2 will attach to numbers you produce here.

## 1. Run it

From Phase 0's setup (WSL assumed; adjust paths if native):

```bash
cd ~/src/llama2.c
./run -m ~/models/stories15M.bin -z ~/models/vocab.bin -t 0.9 -p 0.9 -n 256
```

Flags (find each in `main` when you read doc 02):

| Flag | Meaning |
| --- | --- |
| `-m` | checkpoint path |
| `-z` | tokenizer (vocab.bin) path |
| `-t` | temperature (0 = greedy) |
| `-p` | top-p (nucleus) probability mass |
| `-n` | number of tokens to generate |
| `-s` | RNG seed |
| `-i` | interactive: type your own prompt |

Expected output: a small, semi-coherent children's story. It's a 15M model trained on TinyStories — it writes like a six-year-old, which is exactly the point: *the machine is dumb, the mechanism is complete.* A 7B model is this same loop with bigger matrices.

Interactive mode:

```bash
./run -m ~/models/stories15M.bin -z ~/models/vocab.bin -i -t 0.8 -p 0.9
> One day, a little girl named Lily found a magic
```

## 2. Measure it (produce the numbers now)

You measured nothing until you've done this section.

```bash
time ./run -m ~/models/stories15M.bin -z ~/models/vocab.bin -t 0 -n 500 > /dev/null
```

Compute tokens/sec: `500 / real_seconds`. Then fill this table in LOG.md:

| Model | Size on disk | tok/s (measured) | tok/s (theory: bandwidth ÷ bytes/token) | ratio |
| --- | --- | --- | --- | --- |
| stories15M (int8 in RAM ≈ 15 MB) | 60 MB | | | |
| stories42M | 170 MB | | | |
| stories110M | 440 MB | | | |

Theory numbers to use: ~30–40 GB/s effective DRAM bandwidth on the 5800H; bytes per token ≈ quantized weight bytes (run.c quantizes the matmul weights to int8 at load; embeddings stay fp32 — reconcile that detail after reading doc 02 §3 and adjust your theory).

Three questions your table must answer:

1. Does tok/s scale like 1/size across the three models? (It should, roughly — that's the bandwidth law made visible.)
2. What's your measured/theory ratio? Below 0.5 means there's overhead worth understanding (single-thread, cache misses, the fp32 embedding read).
3. Double the prompt to 200 tokens with `-n 100`: why does prompt time barely register relative to generation? (Prefill vs decode — Phase 0 doc 03 §1.)

## 3. Play with sampling before reading about it

You'll read sampling theory in Phase 2 doc 03. First, build intuition with the machine:

```bash
./run -m ~/models/stories15M.bin -z ~/models/vocab.bin -t 0    -n 120   # greedy: same story every time
./run -m ~/models/stories15M.bin -z ~/models/vocab.bin -t 0.5  -n 120 -s 1
./run -m ~/models/stories15M.bin -z ~/models/vocab.bin -t 1.0  -n 120 -s 1
./run -m ~/models/stories15M.bin -z ~/models/vocab.bin -t 2.0  -n 120 -s 1
```

Watch what happens at t=2.0. That meltdowen is the distribution flattening — you're seeing temperature as a literal division of logits. Keep the outputs; you'll explain them precisely in Phase 2.

## 4. What you should be able to say now

Before doc 02, you should already be able to say (from Phase 0):

- What the 60 MB file contains, and in what order.
- What the main loop must look like: encode → forward → sample → decode.
- Why generation speed is a bandwidth number.

If any of those are shaky, the guided tour will feel like drinking from a firehose. Re-read the Phase 0 doc; it's shorter than the tour will feel.
