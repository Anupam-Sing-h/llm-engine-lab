"""Run matched b6000 CLI workloads. Print one JSON record per fresh process."""
import argparse
import ctypes
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time


class MemoryCounters(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t) for name in (
            "peak_ws", "ws", "peak_paged", "paged", "peak_nonpaged",
            "nonpaged", "pagefile", "peak_pagefile")]


def benchmark(cache, quant, layers, round_number):
    model = cache / f"SmolLM2-135M-Instruct-{quant}.gguf"
    prompt = ("The fox crossed the quiet river. " * 16).rstrip()
    cmd = [str(cache / "b6000/llama-cli.exe"), "-m", str(model), "-p", prompt,
           "-n", "32", "-t", "4", "-tb", "4", "-c", "2048", "-b", "128",
           "-ub", "128", "-ngl", str(layers), "--no-op-offload",
           "--no-conversation", "--ignore-eos", "--temp", "0", "--seed", "42",
           "--simple-io"]
    with tempfile.TemporaryFile() as smi, tempfile.TemporaryFile() as stderr:
        monitor = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
                                    "--format=csv,noheader,nounits", "-lms", "50"],
                                   stdout=smi)
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=stderr)
            counters = MemoryCounters()
            peak = 0
            while proc.poll() is None:
                if ctypes.windll.psapi.GetProcessMemoryInfo(
                        ctypes.c_void_p(int(proc._handle)), ctypes.byref(counters),
                        ctypes.sizeof(counters)):
                    peak = max(peak, counters.peak_ws)
                time.sleep(.01)
        finally:
            monitor.terminate()
            monitor.wait()
        stderr.seek(0)
        log = stderr.read().decode("utf-8", errors="replace")
        if proc.returncode or not peak:
            raise RuntimeError(log)
        smi.seek(0)
        gpu = [int(s) for s in smi.read().splitlines() if s.strip().isdigit()]
    record = dict(quant=quant, requested=layers, round=round_number,
                  peak_ws_bytes=peak, device_peak_MiB=max(gpu, default=None))
    for key, pattern in (("pp", "prompt eval"), ("tg", "eval")):
        pattern = r"llama_perf_context_print:\s+" + pattern
        match = re.search(pattern + r" time\s*=.*?/\s*(\d+) (?:runs|tokens).*?,\s*([\d.]+) tokens per second", log)
        record[key + "_count"] = int(match[1])
        record[key + "_rate"] = float(match[2])
    if (record["pp_count"], record["tg_count"]) != (112, 31):
        raise ValueError(f"unexpected workload counts: {record}")
    record["placement"] = [line.strip() for line in log.splitlines()
                           if any(term in line for term in
                                  ("offloaded ", "buffer size =", "graph splits ="))]
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--check-cap", action="store_true",
                        help="compare 31 with 99 requested offload layers")
    args = parser.parse_args()
    configs = [("Q8_0", n) for n in (0, 15, 30, 31)] + [("Q4_K_M", 0)]
    if args.check_cap:
        configs = [("Q8_0", 31), ("Q8_0", 99)]
    for i in range(6):  # Discard round zero. Reverse alternate rounds.
        for q, n in (reversed(configs) if i % 2 else configs):
            print(json.dumps(benchmark(args.cache, q, n, i)), flush=True)
