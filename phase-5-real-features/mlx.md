# M2 prompt cache experiment

M2 Metal and MLX-LM are unmeasured in this Windows session. There are zero M2 runs, so TTFT, decode rates and spreads are unknown. The b6000 tokenizer on Windows counted 896 IDs for the exact prompt in `bench_mlx.py`. The first seven were `504 16438 14997 260 8354 4626 30`.

On the M2, run these commands from the checkout with a fresh virtual environment. The converter reads the pinned source snapshot and writes MLX weights with four-bit affine quantization in groups of 64. It casts floating-point weights to FP16 before quantization. Record the resolved environment alongside the samples.

```sh
python3 -m venv /tmp/phase5-mlx-env
. /tmp/phase5-mlx-env/bin/activate
python -m pip install 'mlx-lm==0.26.3' 'transformers==4.55.4'
python -m pip freeze
sysctl -n machdep.cpu.brand_string
sw_vers
export MLX_MODEL_DIR="$(mktemp -d)/smol-4bit"
python -c 'import os; from mlx_lm.convert import convert; convert(hf_path="HuggingFaceTB/SmolLM2-135M-Instruct", revision="12fd25f77366fa6b3b4b768ec3050bf629380bac", mlx_path=os.environ["MLX_MODEL_DIR"], quantize=True, q_group_size=64, q_bits=4, dtype="float16")'
OMP_NUM_THREADS=1 python phase-5-real-features/bench_mlx.py "$MLX_MODEL_DIR"
```

Both paths keep one loaded model and use the Metal device. The prompt is the sentence `The fox crossed the quiet river.` repeated 128 times with single spaces. The empty-cache request evaluates all 896 IDs. The reused request restores unquantized K/V for the first 512 IDs before timing and evaluates the remaining 384. Each trial starts with fresh per-request cache state. Both use 512-token prefill chunks and the same greedy 32-token output budget. The runner fails on any output-ID mismatch. [MLX-LM conversion](https://github.com/ml-explore/mlx-lm/blob/v0.26.3/mlx_lm/convert.py) · [Cache persistence](https://github.com/ml-explore/mlx-lm/blob/v0.26.3/mlx_lm/models/cache.py)

TTFT runs from submission of prepared token IDs until the generator yields its first token ID to Python. Decode throughput divides the next 31 IDs by the interval from the first yield to the last. The comparison excludes model load, tokenization, prefix construction and cache file I/O. The script discards one pair, alternates execution order and reports five samples per path with median, minimum and maximum. [Generation API](https://github.com/ml-explore/mlx-lm/blob/v0.26.3/mlx_lm/generate.py)

The four-position KV lab projected ten K/V pairs on replay and four with caching. Both paths scored ten positions and produced the same outputs. Here prefix reuse saves 512 positions of prefill work, while every later query still attends to the prefix. That predicts lower TTFT. Both runs decode at the same context depths, so the lab gives no comparable prediction of a decode speedup. [KV-cache lab](../labs/0004-kv-cache/README.md)
