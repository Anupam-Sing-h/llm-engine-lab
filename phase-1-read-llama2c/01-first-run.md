# 01. Run and measure TinyStories

Build and download the model with the [Phase 0 setup](../phase-0-foundations/04-environment-setup-windows.md). Then run Stories15M from your `llama2.c` checkout so it can find `tokenizer.bin`.

## Generate the first story

In WSL:

```bash
cd ~/src/llama2.c
./run ~/models/stories15M.bin -i "Once" -n 120 -t 0
```

On native Windows, run this from the checkout after placing `stories15M.bin` beside `run.exe`:

```powershell
.\run.exe .\stories15M.bin -i "Once" -n 120 -t 0
```

Stories15M learns from short children's stories. Expect a short continuation, followed by `achieved tok/s` on stderr. Upstream `run.c` uses FP32 weights. Its separate `runq.c` path reads quantized checkpoints. [Upstream build and run instructions](https://github.com/karpathy/llama2.c#feel-the-magic) · [Upstream FP32 weight loader](https://github.com/karpathy/llama2.c/blob/master/run.c#L144-L169)

| Argument | Meaning |
| --- | --- |
| First positional argument | Checkpoint file |
| `-i` | Prompt text |
| `-n` | Maximum forward steps, including prompt steps, capped at the model's context length |
| `-t` | Temperature. Zero takes the highest logit |
| `-p` | Top-p probability threshold |
| `-s` | Positive random seed for repeatable sampling |
| `-z` | Custom tokenizer file. The default is `tokenizer.bin` |

## Measure a repeatable baseline

Run the same command three times. Record the median of `achieved tok/s` in [LOG.md](../LOG.md). Keep the prompt, step limit, compiler flags, and thread count fixed when comparing checkpoints. The reported throughput starts after the first iteration. With a multi-token prompt it includes the remaining prompt steps, so keep the prompt short for this comparison. [Upstream timing loop](https://github.com/karpathy/llama2.c/blob/master/run.c#L671-L719)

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

Continue to the [guided source tour](02-guided-tour-of-run-c.md). Bring the command you ran, your throughput notes, and a sketch of which stages repeat for each position.
