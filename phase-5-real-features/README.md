# Phase 5 — Real engine features

Three features separate a toy from an engine: a real container format, int4-class quantization, and GPU offload. Each doc is buildable against your `nano.c` or against llama.cpp directly.

| Doc | Build target | You'll produce |
| --- | --- | --- |
| [01-gguf-format.md](01-gguf-format.md) | A GGUF metadata dumper (Python) | The ability to open any GGUF and read its table of contents |
| [02-int4-quantization.md](02-int4-quantization.md) | Q8_0 in `nano.c` | int-block quantization from the implementer's side |
| [03-gpu-offload.md](03-gpu-offload.md) | llama.cpp `-ngl` sweep on the GTX 1650 | The offload cliff, measured and explained |

**Exit criteria** (ROADMAP.md): parse GGUF by hand; explain Q8_0 blocks and dequant-in-matmul; explain your measured offload cliff in bandwidth terms.

Do the docs in order — 01 is pure parsing (a rest day), 02 is real engine code, 03 is the hardware day. This is the phase where the 4 GB ceiling and the M2 stop being constraints and start being instruments.
