# Phase 5 — Real engine features

Three features separate a toy from an engine: a real container format, int4-class quantization, and GPU offload. Each doc is buildable against your `nano.c` or against llama.cpp directly.

| Doc | Build target | You'll produce |
| --- | --- | --- |
| [01-gguf-format.md](01-gguf-format.md) | A GGUF metadata dumper (Python) | The ability to open any GGUF and read its table of contents |
| [02-int4-quantization.md](02-int4-quantization.md) | Q8_0 in `nano.c` | int-block quantization from the implementer's side |
| [03-gpu-offload.md](03-gpu-offload.md) | llama.cpp `-ngl` sweep on the GTX 1650 | The offload cliff, measured and explained |

**Exit criteria** (ROADMAP.md): parse GGUF by hand; explain Q8_0 blocks and dequant-in-matmul; explain your measured offload cliff in bandwidth terms.

Do them in this order: 01 parsing, 02 implementation, the [artifact inspection](inspection.md), the [Q8_0 block check](quantization.md), then 03 hardware. Finish with the optional [M2 prompt-cache experiment](mlx.md) and the [capstone](../lessons/capstone-will-it-fit.html). That is the phase where the 4 GB ceiling and the M2 stop being constraints and start being instruments.

## Reproduce the SmolLM2 run

Start with the [Phase 5 lab log](../LOG.md#phase-5--smollm2-on-the-ryzen-and-gtx) for the fixtures, commands, Ryzen and GTX measurements, architecture traces and 4,096-position fit check. The [inspector walkthrough](inspection.md) follows a source tensor and a chat turn into both GGUFs. The [block comparison](quantization.md) checks C against b6000. The [M2 procedure](mlx.md) defines the cold and reused-prefix experiment. Run `python paged_kv.py` from this directory to replay the two-request schedule.
