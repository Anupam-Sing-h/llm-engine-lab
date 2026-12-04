"""Cross-check the two SmolLM2 GGUF fixtures and tokenize one templated turn."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

from gguf import GGUFReader
from jinja2 import StrictUndefined
from jinja2.sandbox import SandboxedEnvironment
from tokenizers import Tokenizer

from gguf_dump import inspect


def compare(path):
    ours = inspect(path)
    upstream = GGUFReader(path)
    assert ours["version"] == upstream.fields["GGUF.version"].contents()
    assert ours["alignment"] == upstream.alignment
    assert ours["data_offset"] == upstream.data_offset
    fields = {k: v.contents() for k, v in upstream.fields.items()
              if not k.startswith("GGUF.")}
    assert ours["metadata"] == fields
    for t, ref in zip(ours["tensors"], upstream.tensors, strict=True):
        assert (t["name"], t["shape"], t["type_id"], t["offset"],
                t["absolute_offset"], t["nbytes"]) == (
            ref.name, ref.shape.tolist(), int(ref.tensor_type),
            ref.data_offset - upstream.data_offset, ref.data_offset, ref.n_bytes
        ), ref.name
    print(path.name, len(fields), "matching keys,", len(upstream.tensors),
          "matching tensors, alignment", upstream.alignment, "data starts", upstream.data_offset)
    print(next(t for t in ours["tensors"] if t["name"] == "blk.0.attn_q.weight"))
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--llama-tokenize", type=Path, required=True)
    args = parser.parse_args()
    source = args.cache / "model.safetensors"
    with source.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == (
            "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c")
        stream.seek(0)
        nbytes, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(nbytes))
    header.pop("__metadata__", None)
    print(len(header), "source tensors; layer 0 Q", header["model.layers.0.self_attn.q_proj.weight"])
    config = json.loads((args.cache / "tokenizer_config.json").read_text("utf-8"))
    render = SandboxedEnvironment(undefined=StrictUndefined).from_string(config["chat_template"])
    prompt = render.render(messages=[{"role": "user", "content": "Hello!"}],
                           add_generation_prompt=True)
    tokenizer = Tokenizer.from_file(str(args.cache / "tokenizer.json"))
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    print(repr(prompt), ids, sep="\n")
    for quant in ["Q8_0", "Q4_K_M"]:
        path = args.cache / f"SmolLM2-135M-Instruct-{quant}.gguf"
        fields = compare(path)
        assert fields["tokenizer.chat_template"] == config["chat_template"]
        cmd = [str(args.llama_tokenize), "-m", str(path), "--ids", "--no-bos",
               "--no-escape", "--log-disable", "-p", prompt]
        actual = json.loads(subprocess.check_output(cmd))
        assert ids == actual, (ids, actual)
        print(len(ids), "token IDs match")


if __name__ == "__main__":
    main()
