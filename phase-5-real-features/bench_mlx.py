"""Compare empty and resident prefix KV on Apple Silicon with MLX-LM 0.26.3."""
import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter


PROMPT = ("The fox crossed the quiet river. " * 128).rstrip()
PREFIX = 512
OUTPUT = 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Locally converted MLX model")
    args = parser.parse_args()
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache

    mx.set_default_device(mx.gpu)
    model, tokenizer = load(str(args.model))
    ids = tokenizer.encode(PROMPT, add_special_tokens=False)
    if len(ids) <= PREFIX:
        raise ValueError("The prompt must have an uncached suffix.")
    full = mx.array(ids)
    suffix = full[PREFIX:]
    mx.eval(full, suffix)
    with TemporaryDirectory() as directory:
        path = str(Path(directory) / "prefix.safetensors")
        cache = make_prompt_cache(model)
        model(full[:PREFIX][None], cache=cache)
        mx.eval([layer.state for layer in cache])
        assert all(layer.offset == PREFIX for layer in cache)
        print("prompt", len(ids), "prefix", PREFIX, "kv_dtype", cache[0].state[0].dtype)
        save_prompt_cache(path, cache)
        del cache
        rows = []
        reference = None
        for rep in range(6):
            modes = ("empty", "reused") if rep % 2 == 0 else ("reused", "empty")
            for mode in modes:
                if mode == "reused":
                    cache = load_prompt_cache(path)
                    mx.eval([layer.state for layer in cache])
                    assert all(layer.offset == PREFIX for layer in cache)
                    inputs = suffix
                else:
                    cache = make_prompt_cache(model)
                    inputs = full
                start = perf_counter()
                stream = generate_step(inputs, model, prompt_cache=cache,
                                       max_tokens=OUTPUT, prefill_step_size=PREFIX)
                first_id, _ = next(stream)
                first = perf_counter()
                result = [first_id]
                for token, _ in stream:
                    result.append(token)
                    if len(result) == OUTPUT:
                        end = perf_counter()
                assert len(result) == OUTPUT
                if reference is None:
                    reference = result
                if result != reference:
                    raise ValueError(f"Greedy output changed: {result} vs {reference}")
                row = dict(rep=rep, mode=mode, ttft_ms=(first-start)*1000,
                           decode_tps=(OUTPUT-1)/(end-first), ids=result)
                print(json.dumps(row))
                if rep:
                    rows.append(row)
        for mode in ("empty", "reused"):
            for key in ("ttft_ms", "decode_tps"):
                values = [row[key] for row in rows if row["mode"] == mode]
                print(mode, key, "median/min/max", median(values), min(values), max(values))


if __name__ == "__main__":
    main()
