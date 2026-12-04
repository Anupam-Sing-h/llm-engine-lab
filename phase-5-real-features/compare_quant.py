"""Check Q8_0 in C and measure weight reconstruction error for both SmolLM2 GGUFs."""
import argparse
from collections import Counter
import ctypes
import json
import math
import os
from pathlib import Path
import struct
import subprocess

import numpy as np

from gguf_dump import BLOCKS, inspect


# ggml_vec_dot_t and ggml_type_traits_cpu from the b6000 ggml-cpu.h.
VecDot = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
                         ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                         ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)


class CpuTraits(ctypes.Structure):
    _fields_ = [("from_float", ctypes.c_void_p), ("vec_dot", VecDot),
                ("vec_dot_type", ctypes.c_int), ("nrows", ctypes.c_int64)]


def load_q8_dot(dll):
    library = ctypes.CDLL(str(dll.resolve()))
    library.ggml_cpu_init.argtypes = []
    library.ggml_cpu_init.restype = None
    library.ggml_cpu_init()
    traits_for = library.ggml_get_type_traits_cpu
    traits_for.argtypes = [ctypes.c_int]
    traits_for.restype = ctypes.POINTER(CpuTraits)
    q8_type = 8
    traits = traits_for(q8_type).contents
    assert traits.vec_dot and traits.vec_dot_type == q8_type
    return traits.vec_dot


def load_decoders(dll):
    names = {"Q8_0": "q8_0", "Q5_0": "q5_0", "Q4_K": "q4_K", "Q6_K": "q6_K"}
    library = ctypes.CDLL(str(dll.resolve()))
    functions = {}
    for kind, suffix in names.items():
        function = getattr(library, f"dequantize_row_{suffix}")
        function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        function.restype = None
        functions[kind] = function
    return functions


def decode(decoders, kind, packed, shape):
    if kind == "F32":
        return packed.view("<f4").reshape(shape)
    out = np.empty(shape, np.float32)
    decoders[kind](packed.ctypes.data, out.ctypes.data, out.size)
    return out


def check_blocks(exe, decoders, dot, data, label):
    count = len(data) // 34
    packed = np.frombuffer(data, np.uint8)
    ref = decode(decoders, "Q8_0", packed, (count, 32))
    result = subprocess.run([str(exe)], input=data, stdout=subprocess.PIPE, check=True)
    numbers = np.fromstring(result.stdout.decode("ascii"), sep=" ", dtype=np.float32)
    np.testing.assert_array_equal(numbers[:-1], ref.ravel())
    codes = np.arange(32) % 13 - 6
    # A scale of 1/8 represents the C program's FP32 activations exactly.
    packed_x = np.frombuffer(struct.pack("<e32b", 0.125, *codes) * count, np.uint8)
    upstream_dot = ctypes.c_float()
    dot(ref.size, ctypes.byref(upstream_dot), 0, packed.ctypes.data, 0,
        packed_x.ctypes.data, 0, 1)
    reference_dot = np.sum(ref * (codes / 8), dtype=np.float64)
    np.testing.assert_allclose([numbers[-1], upstream_dot.value], reference_dot,
                               rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(numbers[-1], upstream_dot.value, rtol=1e-6, atol=1e-7)
    print(f"{label}: {count} blocks, decode max error 0, "
          f"C dot {numbers[-1]:.10g}, ggml CPU dot {upstream_dot.value:.10g}, "
          f"FP64 reference dot {reference_dot:.10g}")


def source_tensor(name, header, data, config):
    direct = {"token_embd.weight": "model.embed_tokens.weight",
              "output_norm.weight": "model.norm.weight"}
    layers = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
              "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
              "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
              "ffn_down": "mlp.down_proj", "ffn_gate": "mlp.gate_proj",
              "ffn_up": "mlp.up_proj"}
    if name in direct:
        source = direct[name]
    else:
        prefix, layer, key, suffix = name.split(".")
        assert prefix == "blk" and suffix == "weight"
        source = f"model.layers.{layer}.{layers[key]}.weight"
    entry = header[source]
    assert entry["dtype"] == "BF16"
    start, stop = entry["data_offsets"]
    values = data[start // 2:stop // 2].reshape(entry["shape"])
    if ".attn_q." in name or ".attn_k." in name:
        heads = config["num_attention_heads" if ".attn_q." in name else "num_key_value_heads"]
        rows, cols = values.shape
        values = values.reshape(heads, 2, rows // (2 * heads), cols)
        values = values.swapaxes(1, 2).reshape(rows, cols)
    return source, values


def compare(path, header, data, config, exe, decoders, dot):
    reader = inspect(path)
    packed_data = np.memmap(path, dtype=np.uint8, mode="r")
    kinds, weights_by_kind = Counter(), Counter()
    count = payload = 0
    abs_sum = sq_sum = max_error = 0.0
    visited = set()
    for tensor in reader["tensors"]:
        name, kind = tensor["name"], tensor["type"]
        source, original = source_tensor(name, header, data, config)
        assert source not in visited
        visited.add(source)
        assert tuple(reversed(tensor["shape"])) == original.shape
        if original.ndim == 1:
            original = original.reshape(1, -1)
        width, block_bytes = BLOCKS[tensor["type_id"]]
        row_bytes = tensor["shape"][0] // width * block_bytes
        begin, size = tensor["absolute_offset"], tensor["nbytes"]
        packed = packed_data[begin:begin + size].reshape(original.shape[0], row_bytes)
        if kind == "Q8_0" and name == "token_embd.weight":
            check_blocks(exe, decoders, dot, packed[0].tobytes(),
                         f"{path.stem} token_embd.weight row 0")
        kinds[kind] += 1
        weights_by_kind[kind] += math.prod(tensor["shape"])
        count += original.size
        payload += size
        for start in range(0, original.shape[0], 256):
            rows = slice(start, start + 256)
            decoded = decode(decoders, kind, packed[rows], original[rows].shape)
            expected = (original[rows].astype(np.uint32) << 16).view(np.float32)
            difference = decoded.astype(np.float64) - expected
            magnitudes = np.abs(difference)
            abs_sum += magnitudes.sum()
            sq_sum += np.square(difference).sum()
            max_error = max(max_error, magnitudes.max())
    assert visited == header.keys() - {"__metadata__"}
    size = path.stat().st_size
    print(path.name)
    for kind in sorted(kinds):
        print(f"  {kind}: {kinds[kind]} tensors, {weights_by_kind[kind]} weights")
    print(f"{count} weights, {size} file bytes, {payload} tensor bytes; "
          f"file {8 * size/count:.6f} bpw, payload {8 * payload/count:.6f} bpw")
    print(f"weight error: MAE {abs_sum/count:.9g}, RMSE {(sq_sum/count)**0.5:.9g}, "
          f"max {max_error:.9g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("q8_exe", type=Path)
    parser.add_argument("ggml_base", type=Path, help="ggml-base.dll from llama.cpp b6000")
    args = parser.parse_args()
    with os.add_dll_directory(str(args.ggml_base.resolve().parent)):
        decoders = load_decoders(args.ggml_base)
        dot = load_q8_dot(args.ggml_base.with_name("ggml-cpu-x64.dll"))
    exe = args.q8_exe.resolve()
    codes = [-128, -127, -1, 0, 1, 63, 126, 127] * 4
    fixture = b"".join(struct.pack("<e32b", scale, *codes) for scale in (0.5, -0.25, 2**-24, 0))
    check_blocks(exe, decoders, dot, fixture, "signed, subnormal and zero scales")
    truncated = subprocess.run([str(exe)], input=fixture[:-1], capture_output=True)
    assert truncated.returncode == 1
    assert b"could not read a complete Q8_0 block" in truncated.stderr
    print("truncated block: rejected")
    config = json.loads((args.artifacts / "config.json").read_text())
    weights = args.artifacts / "model.safetensors"
    with weights.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(size))
    data = np.memmap(weights, dtype="<u2", mode="r", offset=8 + size)
    for variant in ("Q8_0", "Q4_K_M"):
        path = args.artifacts / f"SmolLM2-135M-Instruct-{variant}.gguf"
        compare(path, header, data, config, exe, decoders, dot)


if __name__ == "__main__":
    main()
