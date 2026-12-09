"""Compare b6000 Vulkan decode at 30 and 31 offloaded layers on Windows."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time


def run(cache, layers, round_number):
    prompt = ("The fox crossed the quiet river. " * 16).rstrip()
    model = cache / "SmolLM2-135M-Instruct-Q8_0.gguf"
    command = [str(cache / "b6000/llama-cli.exe"), "-m", str(model), "-p", prompt,
               "-n", "512", "-c", "2048", "-b", "128", "-ub", "128", "-ngl", str(layers),
               "-t", "4", "-tb", "4", "--no-op-offload", "--no-conversation",
               "--ignore-eos", "--temp", "0", "--seed", "42", "--simple-io"]
    fields = ("pstate", "clocks.gr", "clocks.mem", "temperature.gpu", "utilization.gpu")
    with tempfile.TemporaryFile() as telemetry:
        monitor = subprocess.Popen(
            ["nvidia-smi", "-i", "0", "--query-gpu=" + ",".join(fields),
             "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=telemetry,
        )
        try:
            time.sleep(0.3)  # Let the sampler start before loading the model.
            result = subprocess.run(command, stdin=subprocess.DEVNULL,
                                    capture_output=True, timeout=120)
        finally:
            monitor.terminate()
            monitor.wait()
        telemetry.seek(0)
        samples = [
            [row[0].strip(), *(int(value) for value in row[1:])]
            for row in csv.reader(telemetry.read().decode("ascii").splitlines())
        ]
    log = result.stderr.decode("utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(log)
    if not samples:
        raise RuntimeError("nvidia-smi produced no clock samples")

    record = dict(round=round_number, layers=layers)
    for name, label, expected_count in (("prompt", "prompt eval", 112), ("decode", "eval", 511)):
        match = re.search(
            rf"llama_perf_context_print:\s+{label} time\s*=.*?/\s*(\d+) "
            r"(?:runs|tokens).*?,\s*([\d.]+) tokens per second", log,
        )
        if not match or int(match[1]) != expected_count:
            raise RuntimeError(f"Unexpected {label} count, expected {expected_count}:\n{log}")
        record[f"{name}_count"] = expected_count
        record[f"{name}_tok_s"] = float(match[2])

    record["placement"] = [
        line.strip() for line in log.splitlines()
        if any(term in line for term in ("offloaded ", "offloading ", "buffer size =",
                                         "graph splits =", "layer  30 assigned"))
    ]
    record["stdout_sha256"] = hashlib.sha256(result.stdout).hexdigest()
    record["gpu_sample_fields"] = fields
    record["gpu_samples"] = samples
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="folder containing the b6000 build and Q8_0 file")
    args = parser.parse_args()
    for round_number in range(9):
        order = (30, 31) if round_number % 2 == 0 else (31, 30)
        for layers in order:
            print(json.dumps(run(args.cache, layers, round_number)), flush=True)


if __name__ == "__main__":
    main()
