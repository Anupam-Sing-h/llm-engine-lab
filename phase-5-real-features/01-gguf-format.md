# 01 — The GGUF format

The container format of the local-inference world: one file holds metadata, tokenizer, and every tensor with its quantization. Hugging Face is full of them; llama.cpp, LM Studio, and Ollama all consume them. You will write a dumper that reads the header, metadata, and tensor directory of any GGUF.

## 1. The layout (top to bottom)

```
[ magic "GGUF" (4 bytes) ][ version (uint32) ]
[ tensor_count (uint64) ][ metadata_kv_count (uint64) ]
[ metadata: kv_count entries, each: string key, uint32 type, value ]
[ tensor directory: tensor_count entries, each:
    string name, uint32 n_dims, uint64 dims[n_dims], uint32 ggml_type,
    uint64 offset (into the tensor data region) ]
[ padding to alignment (typically 32 bytes) ]
[ tensor data: one big blob; each tensor's bytes at its offset ]
```

Every count is explicit; every string is `uint64 length + UTF-8 bytes`. This is a self-describing file — a table of contents plus a data region, nothing more exotic.

## 2. Metadata: the model's паспорт (passport)

The KV section is where the *seven numbers from Phase 0* live, plus everything an engine needs:

Keys you'll find (names vary slightly by arch):

- `general.architecture`, `general.name` — what family
- `llama.context_length` — trained max context (Phase 2 doc 02's ceiling)
- `llama.embedding_length` — dim; `llama.block_count` — n_layers; `llama.attention.head_count` (+ `_kv` for GQA)
- `llama.rope.freq_base`, expert counts for MoE models
- `tokenizer.ggml.model`, `tokenizer.ggml.tokens`, `.scores`, `.merges` — the whole tokenizer embedded (the model's vocabulary from Phase 2 doc 01, self-contained)
- `tokenizer.chat_template` — the special-token printf format from Phase 2 doc 01 §4
- `*.quantized_by` / file type hints

Your dumper should print all of this. **The exercise's real payoff:** open a 7B GGUF and find `attention.head_count = 32, head_count_kv = 8` — GQA, seen in metadata, exactly as Phase 2 doc 02 §2 described. Then find the MoE keys on an expert model and locate `expert_count` and `expert_used_count` — the 26B-total/5.4B-active split of Phase 2 doc 07, stored as file metadata.

## 3. The tensor directory

Each entry: name (conventionally `token_embd.weight`, `blk.0.attn_q.weight`, `blk.0.ffn_gate.weight`, `output.weight` — the Phase 0 doc 02 manifest in modern naming), shape, and a **ggml type**: `F32`, `F16`, `Q8_0`, `Q4_K`, `IQ4_XS`, ... The quant zoo from Phase 2 doc 04 §3 — each name is a concrete byte layout in the data region.

Note what GGUF **solves** versus your Phase 3/4 `.bin`: named tensors (order-independent), per-tensor formats (mix Q8 attention with Q4 FFN — the `_M` suffixes), embedded tokenizer+template (one file = whole model), versioned metadata. This is what "a model format" is: logistics, not math.

## 4. Build: `gguf_dump.py`

Skeleton to complete (the types table and value-reader switch are the actual exercise):

```python
GGUF_TYPES = {0: 'UINT8', 1: 'INT8', 2: 'UINT16', ...}   # fill from the spec
# every value type reads: fixed-width little-endian (struct.unpack),
# arrays read a length then elements, strings read a length then bytes

def read_string(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8')

def dump(path):
    f = open(path, 'rb')
    assert f.read(4) == b'GGUF', "not a GGUF file"
    version, = struct.unpack('<I', f.read(4))
    n_tensors, n_kv = struct.unpack('<QQ', f.read(16))
    # TODO: read n_kv entries {key: str, type: uint32, value: per type}
    # TODO: read n_tensors entries {name, n_dims, dims, type, offset}
    # TODO: print a table: metadata keys of interest + every tensor with
    #       its shape, type name, and bytes = product(dims) * bytes_per(type)
```

Validation, two ways:

- **Internal:** the sum of per-tensor extents fits the file size; offsets don't overlap.
- **External:** cross-check against `gguf-dump` (llama.cpp ships `gguf` tools, or the `gguf` Python package) on the same file. Where outputs disagree, you found a subtlety worth an hour (alignment padding is the classic one).

Get any small Q4 model from Hugging Face (a 0.5–1B model at Q8_0 and at Q4_K_M — a few hundred MB total) and dump both. Compare per-tensor type lists — you should see the `_M` pattern: some tensors kept at higher precision than others, *per file*, exactly as Phase 2 doc 04 §3 promised.

## 5. Deliverables

1. `gguf_dump.py` working on any GGUF you feed it (keep it; Phase 6's llama.cpp codebase will feel familiar once you've parsed its file format by hand).
2. In LOG.md, for one real model: the seven config numbers as read from metadata; the GQA head counts; the per-tensor quant mix; total tensor bytes vs file size on disk.
3. One sentence on what GGUF gives over the raw `.bin` you used in Phases 3–4 — and one feature it *lacks* (hint: think about what isn't in the file — weights' *training* provenance, calibration data, or anything about your hardware).
