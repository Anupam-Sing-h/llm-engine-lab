# Cross-check protocol (the Phase 3 acceptance harness)

Your oracle is `my_run.c` from Phase 1 Exercise 2 (the modified `run.c` with the `-l` top-5 logits probe). If you didn't keep it, rebuild it now — that was its purpose.

## Setup

Add to `my_run.c`'s probe path one extra dump: after consuming the prompt, print the top-5 `(id, logit)` pairs to stderr (E2's exact output). Your Python engine's `--probe` flag prints the same thing.

Common inputs, fixed forever:

```
prompt:    "One day, a little girl named Lily found a magic"
model:     stories15M.bin
temp/topp: greedy for token-id comparison; probe for logit comparison
```

## The three checks

### Check A — config and load (after M0)

Python `load_checkpoint` prints (add a temporary debug print):
```
dim=288 hidden=768 layers=6 heads=6 kv_heads=6 vocab=32000 seq=256 tied=True
```
Match `run.c`'s startup behavior exactly. If anything differs, stop — everything downstream inherits the error.

### Check B — logits after prompt (after M4)

```bash
./my_run -m ~/models/stories15M.bin -z ~/models/vocab.bin -l \
    "One day, a little girl named Lily found a magic" -t 0 -n 1 2>probe_c.txt
python3 work/engine_stubs.py -m ~/models/stories15M.bin -z ~/models/vocab.bin \
    -p "One day, a little girl named Lily found a magic" --probe -t 0 -n 1 2>probe_py.txt
```

**Pass:** top-5 token **ids identical**, and cosine similarity of the full 32000-logit vectors > 0.999 (compare the vectors if you dumped them; if you only have top-5, ids matching + logit values within ~0.5 absolute is the practical bar).

**Why not bit-exact:** `run.c` quantizes matmul weights to int8 at load; your engine is fp32. This tolerance is *by design* — it is Phase 2 doc 04 made visible in your own numbers. If the ids match but logit *ordering* differs near the top, that's the quantization noise you predicted.

### Check C — greedy token stream (after M6)

Compare generated token ids (add a debug print of each chosen id) for `-t 0`:

- **Expect:** identical for roughly the first 5–15 tokens, then divergence.
- **Why:** fp32 vs int8 differences are sub-threshold early (distribution is peaked); once one argmax flips, the trajectories separate — chaos-theory-style sensitivity, not a bug.
- **Fail:** divergence at token 1–2 = a real bug. Grep your memory: RoPE pair order, gelu placement, cache slice off-by-one. Use the M2/M3 element-wise dumps to bisect layer by layer.

## Keeping score

Record in LOG.md per check: the numbers (similarity, tokens-before-divergence), and one sentence of explanation. "Pass, similarity 0.9995, diverged at token 11" plus an explanation is the deliverable — not just "works."

## After the harness passes

You never need it again — until Phase 4, where the same protocol re-runs with your C port in the Python seat's place, and this time **bit-exactness is expected** (both fp32, same summation order if you port faithfully — write down whether you achieve it, and explain either outcome).
