"""Measure CPU copy bandwidth and exercise one symmetric int8 group."""

import math
import statistics
import time

import numpy as np


LAYERS = 6
WIDTH = 288
HIDDEN = 768
VOCAB = 32_000
FP32_BYTES = 4
# Stories15M has one KV head per query head, so total KV width equals WIDTH.
DENSE_BYTES = FP32_BYTES * (LAYERS * (4 * WIDTH**2 + 3 * WIDTH * HIDDEN) + VOCAB * WIDTH)


def kv_read_bytes(positions):
    return LAYERS * 2 * positions * WIDTH * FP32_BYTES


def measure_copy_bandwidth():
    # Each buffer is 64 MiB. First-touch both before timing steady copies.
    source = np.full(16 * 1024**2, 1, dtype=np.float32)
    destination = np.empty_like(source)
    for _ in range(2):
        np.copyto(destination, source)
    rates = []
    for _ in range(9):
        start = time.perf_counter_ns()
        np.copyto(destination, source)
        rates.append(2 * source.nbytes / (time.perf_counter_ns() - start))
    if destination[0] != 1 or destination[-1] != 1:
        raise RuntimeError("copy did not preserve the source values")
    return rates


def quantize(values):
    peak = max(abs(value) for value in values)
    if peak == 0:
        return 0.0, [0] * len(values), [0.0] * len(values)
    scale = peak / 127
    # Round half away from zero, the rule used by C roundf.
    codes = [int(math.copysign(math.floor(abs(value) / peak * 127 + 0.5), value)) for value in values]
    restored = [code * scale for code in codes]
    return scale, codes, restored


def main():
    rates = measure_copy_bandwidth()
    bandwidth = statistics.median(rates)
    print("Copy GB/s samples:", ", ".join(f"{rate:.3f}" for rate in rates))
    print(f"Copy GB/s median={bandwidth:.3f} min={min(rates):.3f} max={max(rates):.3f} n={len(rates)}")
    print(f"Stories15M dense matrix and classifier payload: {DENSE_BYTES:,} bytes/token")
    for positions in (16, 256):
        kv = kv_read_bytes(positions)
        estimate = bandwidth * 1e9 / (DENSE_BYTES + kv)
        print(f"Visible positions={positions:3}  KV read={kv:,} bytes  estimate={estimate:.2f} tok/s")

    for label, vector in (("baseline", [-1, -0.5, 0.1, 0.5, 1]), ("outlier", [-1, -0.5, 0.1, 0.5, 8])):
        scale, codes, restored = quantize(vector)
        errors = [abs(source - result) for source, result in zip(vector, restored)]
        rmse = math.sqrt(statistics.mean(error**2 for error in errors))
        values = ", ".join(f"{value:.6f}" for value in restored)
        print(f"{label} scale={scale:.9f} codes={codes} reconstructed=[{values}]")
        print(f"  max_abs_error={max(errors):.9f} rmse={rmse:.9f} bytes=20 FP32 vs 9 int8 + scale")


if __name__ == "__main__":
    main()
