# Phase 3 milestones

Work from `phase-3-build-numpy/`. Use [the parity protocol](tests/README.md) for the fixed inputs, upstream build, and comparison commands. Record your observations in [LOG.md](../LOG.md).

## M0 · Load the checkpoint

Read seven little-endian signed 32-bit integers, followed by the FP32 tensors in [file order](../phase-0-foundations/02-transformer-anatomy.md#6-the-full-tensor-manifest-whats-in-the-checkpoint-file-in-order). The header is 28 bytes. The vocabulary count is positive for tied weights and negative for a separate classifier. Use its magnitude for tensor shapes.

Print the config and verify that Stories15M uses a tied classifier. The embeddings start at byte 28 and have shape `(32000, 288)`. Q weights have shape `(6, 288, 288)`. FFN gate weights have shape `(6, 768, 288)`. Compare the expected byte count with the file size. Include both legacy RoPE blocks in the count.

## M1 · RMSNorm, SiLU, and softmax

Use [the math toolkit](../phase-0-foundations/03-math-toolkit.md). Compare RMSNorm on four ones with gains of two against your hand calculation. Verify that softmax gives the same result on `[1000, 1001, 999]` and `[0, 1, -1]`. Check SiLU at zero and at one against `x / (1 + exp(-x))`. SiLU at one is about 0.73106.

## M2 · Check one projection

In your Phase 1 `my_run.c` probe, print layer-zero `xb` after attention RMSNorm and `q` after its projection, before RoPE. Use the fixed input ID 1 at position 0. Compare with `w['wq'][0] @ xb` in Python. Print enough digits to distinguish rounding from a row or stride error.

## M3 · Add RoPE and cached attention

Compute the frequency for each even head coordinate `i` as `1 / 10000**(i / head_size)`. Multiply by the position to get the angle. Rotate the Q and K pairs. The pinned C runner skips the stored RoPE blocks.

Replay IDs `[1, 3118]` in order. At position 0, the rotation is the identity. At position 1, check a pair by hand and compare the first layer's attention residual with your C dump. Each head must score two keys at position 1, including the key it just wrote. For grouped-query attention, try a small configuration with two query heads and one KV head. Check that the two query heads read the same KV head.

## M4 · Compare all logits

Complete the residuals, the final norm, and the classifier. The FFN gate is `SiLU(W1 @ xb) * (W3 @ xb)`, followed by `W2`. Replay the fixed IDs in [Check B](tests/README.md#check-b-compare-full-logits-on-fixed-ids) and compare all 32,000 logits at every position. If the comparison fails, locate the first token position and inspect the Q projection, rotation, attention residual, and FFN in that order.

## M5 · Match the tokenizer

Read `tokenizer.bin`. Its four-byte maximum piece length is followed by one scored record per vocabulary entry. Start with BOS and a dummy space for a nonempty prompt. Split the input into UTF-8 code points, and map an unknown code point to fallback IDs for its bytes. Repeatedly merge the highest-scoring adjacent pair. Prefer the leftmost pair on a tie.

Compare exact IDs for the whitespace and Unicode prompts in [Check C](tests/README.md#check-c-compare-tokenization-and-greedy-generation). When decoding, remove one dummy space after BOS. Convert each `<0xHH>` piece into a byte and assemble UTF-8 across pieces. Check that your decoder restores the Unicode test prompt.

## M6 · Generate and sample

Make greedy generation match the pinned C runner's IDs on the fixed prompts. Count a total of `-n` forward steps, which include prompt processing. The logits from the last prompt ID select the first generated ID. Use zero steps on the command line to select the full context. The upstream generate loop stops when it selects BOS.

For a positive temperature, apply softmax after scaling the logits. In top-p sampling, keep the entry that first takes cumulative probability above the threshold. Repeat a NumPy run with `-t 0.8 --topp 0.9 -s 42` to check your seeded sampler.

## M7 · Measure

Record how many prompt IDs and generated IDs each run uses. Compare two prompt lengths with the same generated-token budget. The Phase 3 loop calls the model once per token during prompt processing and generation. Time the regions separately and label which includes the forward pass that produced the first generated ID. Bring these measurements and your verified FP32 engine to [Phase 4](../phase-4-port-to-c/README.md).
