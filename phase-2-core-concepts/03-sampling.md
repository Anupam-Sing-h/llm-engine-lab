# 03 — Sampling

A forward pass produces one logit per vocabulary entry. The sampler uses those scores to choose the next token ID. You can trace one decision in [Lesson 0003](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0003-softmax-and-sampling.html).

## From logits to a draw

1. For greedy decoding, return the ID with the largest logit. Resolve ties consistently. This is the usual meaning of setting temperature to zero.
2. For a positive temperature `T`, subtract the largest logit from each score, divide by `T`, and exponentiate. Divide each result by their sum. Subtracting the maximum keeps the exponentials at or below one and preserves their ratios.
3. Apply the chosen filters. In this lesson, top-k keeps the highest-scoring `k` tokens. Normalize their probabilities, then let top-p keep the shortest leading list whose probabilities sum to at least `p`. Include the token that reaches or crosses that threshold.
4. Normalize the remaining probabilities. Lay them end to end on the interval from zero to one. Draw a number in that interval, including zero and excluding one. Return the first token whose cumulative probability exceeds the draw.

A production engine may order its filters differently. When comparing engines, record the sampler order along with the settings.

## Predict the effect of temperature

Imagine two logits that differ by 1. At temperature 1, the higher-scoring token is about 2.72 times as likely. At temperature 2, its advantage shrinks to about 1.65. The probability ratio is `exp((higher − lower) / T)`.

Positive temperature preserves rank, so a fixed top-k keeps the same IDs if the tie rule stays the same. Top-p depends on probability mass. Raising the temperature can bring more IDs into the set.

**Try it.** Use logits `[3, 2, 1, 0]`, keep all four candidates with top-k, and set top-p to 0.90. At temperature 1, the first two candidates account for about 88.1%, so top-p keeps three. At temperature 2, the first three account for about 89.8%, so all four survive. Change the draw while holding the logits and filters fixed. Which values select the last candidate?

## Other ways to choose candidates

- **Min-p** sets the cutoff relative to the most probable token. With a leading probability of 0.60 and min-p of 0.10, a candidate needs probability 0.06 or higher to survive. [Min-p sampling paper](https://arxiv.org/abs/2407.01082)
- **Repetition penalties** use the generated history to adjust scores before the draw. A penalty can suppress an unwanted repeated phrase or a name that the answer genuinely needs.
- **Locally typical sampling** favors candidates whose surprise is close to the distribution's expected surprise. The surprise of a candidate with probability p is −log₂(p) bits. [Locally typical sampling paper](https://arxiv.org/abs/2202.00666)
- **Mirostat** uses feedback from the surprise of previously generated tokens to adjust the next sampling step toward a target average surprise. [Mirostat paper](https://arxiv.org/abs/2007.14966)

## Trace the sampler in an engine

Open the upstream sampler and follow the temperature-zero branch. On the random branch, find where it applies softmax, keeps the crossing entry for top-p, and uses the random draw. The C example implements greedy and nucleus sampling. The interactive lesson adds top-k so you can experiment with the order. [Source for llama2.c](https://github.com/karpathy/llama2.c/blob/master/run.c)

For a hardware drill, pick one prompt, a model, and a seed. Keep the prompt, model, and runtime fixed. Record the candidates at the first generation step under two temperatures. Then keep the settings fixed and vary the seed. Compare the first selected token before comparing whole replies. Once two replies choose different IDs, their later forward passes condition on different histories.

A sampler can select a low-ranked token if it survives the filters. Greedy decoding always picks a maximum, even when that token starts an incorrect answer. Check factual correctness separately from repeatability.
