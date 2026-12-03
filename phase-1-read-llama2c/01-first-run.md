# 01. Run and measure TinyStories

Build the runner and download the checkpoint with the [CPU setup](../phase-0-foundations/04-environment-setup-windows.md). Before running it, sketch which file supplies the vocabulary and which supplies the weights. The shell starts `run`. The runner reads both files and uses the CPU to compute the next-token scores.

## Generate the first story

Run this command in Ubuntu under WSL2 or in macOS Terminal.

```bash
cd "${LLAMA2C:-$HOME/src/llama2.c}"
./run "${STORIES15M:-$HOME/models/stories15M.bin}" -z tokenizer.bin -i "Once" -n 8 -t 0
```

On native Windows, open PowerShell in the upstream checkout.

```powershell
.\run.exe "$HOME/models/stories15M.bin" -z tokenizer.bin -i "Once" -n 8 -t 0
```

The eight-step check prints `Once upon a time, there was a`. The first word echoes the prompt. The runner prints `achieved tok/s` on stderr. Save the command and continuation in [LOG.md](../LOG.md). Upstream `run.c` uses FP32 weights. Its separate `runq.c` path reads quantized checkpoints. [Pinned FP32 loader](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L143-L169)

| Argument | Meaning |
| --- | --- |
| First positional argument | Checkpoint file |
| `-i` | Prompt text |
| `-n` | Total forward step budget, including prompt steps. Zero or a value above the context length uses the full context |
| `-t` | Temperature. Zero takes the highest logit |
| `-p` | Top-p probability threshold |
| `-s` | Positive random seed for repeatable sampling |
| `-z` | Custom tokenizer file. The default is `tokenizer.bin` |

## Measure a repeatable baseline

Change the step limit to 120 and run the same command three times. Record the median of `achieved tok/s` in [LOG.md](../LOG.md). Keep the prompt, step limit, compiler flags, and thread count fixed when comparing checkpoints. The reported throughput starts after the first iteration. With a multi-token prompt it includes the remaining prompt steps, so keep the prompt short for this comparison. [Pinned timing loop](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L732-L779)

| Checkpoint | Approximate file size | Measured tokens/s | Bandwidth ÷ file size estimate |
| --- | ---: | ---: | ---: |
| Stories15M | 60 MB | | |
| Stories42M | 170 MB | | |
| Stories110M | 440 MB | | |

The last column uses file size as a rough proxy for weight traffic. Divide the measured rate by that estimate. Explain how cache traffic, the indexed embedding row, thread count, and compute might affect the ratio. To isolate prefill and decode timings later, instrument the loop where it switches from consuming prompt tokens to sampling.

## Change the sampler

```bash
./run ~/models/stories15M.bin -i "Once" -n 120 -t 0.5 -p 0.9 -s 1
./run ~/models/stories15M.bin -i "Once" -n 120 -t 1.0 -p 0.9 -s 1
./run ~/models/stories15M.bin -i "Once" -n 120 -t 2.0 -p 0.9 -s 1
```

Keep the three outputs. In the [sampling lesson](https://anupam-sing-h.github.io/llm-engine-lab/lessons/0003-softmax-and-sampling.html), trace what temperature does to the logits before you explain changes in the stories.

Follow [one attention head](https://anupam-sing-h.github.io/llm-engine-lab/lessons/foundations-one-attention-head.html) in Unit 0.3, then start the [guided source tour](02-guided-tour-of-run-c.md#unit-11--checkpoint-and-buffer-lifetimes) in Unit 1.1. Bring the command you ran, your throughput notes, and a sketch of which stages repeat for each position.
