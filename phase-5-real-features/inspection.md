# Inspecting the SmolLM2 artifacts

The Windows run used Python 3.13 with the following PowerShell commands from the repository root. Set `$p` to a Python executable on another machine. The dumper needs only the Python standard library.

```powershell
$c = "$env:USERPROFILE/AppData/Local/llm-engine-lab-phase5"
$p = "$env:USERPROFILE/AppData/Local/Programs/Python/Python313/python.exe"
$env:PYTHONPATH = "$env:USERPROFILE/AppData/Local/Temp/phase5-inspector-packages"
& $p -m pip install --target $env:PYTHONPATH gguf==0.17.1 jinja2==3.1.6 tokenizers==0.22.1
& $p phase-5-real-features/gguf_dump.py "$c/SmolLM2-135M-Instruct-Q8_0.gguf"
& $p phase-5-real-features/check_inspection.py $c --llama-tokenize "$c/b6000/llama-tokenize.exe"
Get-FileHash "$c/*.gguf","$c/model.safetensors"
git hash-object "$c/config.json" "$c/tokenizer.json" "$c/tokenizer_config.json"
```

## File identity

The JSON files matched the publisher's Git blob IDs. The large files matched the LFS SHA-256 digests. These revisions identify the inspected snapshots. The quantizer's model card identifies the source repository without pinning its checkout. [Source snapshot](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) · [GGUF snapshot](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c)

| File | Bytes | Digest |
| --- | ---: | --- |
| config.json | 861 | `36293b6099200eb8aeb55ae2c01bca2ba46d80d0` |
| tokenizer.json | 2,104,556 | `f922b1797f0c88e71addc8393787831f2477a4bd` |
| tokenizer_config.json | 3,764 | `8c7b22013909450429303ed10be4398bd63f5457` |
| model.safetensors | 269,060,552 | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| Q8_0 GGUF | 144,811,360 | `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` |
| Q4_K_M GGUF | 105,454,432 | `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d` |

## From a source tensor to its bytes on disk

The source config describes a 30-layer Llama with width 576, a 1,536-wide feed-forward layer, nine query heads, three KV heads, and 8,192 positions. Each head has 64 channels. Tying the output and input embeddings lets both use the same 49,152-row table. Both GGUFs have 272 tensors, the same count as the safetensors header.

Layer zero's `model.layers.0.self_attn.q_proj.weight` has shape [576, 576]. It occupies bytes [62,818,560, 63,482,112) relative to the safetensors payload, two bytes per BF16 element. The Llama converter renames tensors and permutes the Q and K projection rows for the rotary embedding layout. It stores the model config, tokenizer and chat template in the GGUF header. The publisher credits llama.cpp b3991 and importance-matrix quantization. Both GGUFs record 210 matrix entries and 141 calibration chunks. This exercise inspected the published outputs. [b3991 converter](https://github.com/ggml-org/llama.cpp/blob/b3991/convert_hf_to_gguf.py) · [Publisher's conversion notes](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/README.md)

| Published file | GGUF tensor | Type | Relative offset | Absolute offset | Payload bytes |
| --- | --- | --- | ---: | ---: | ---: |
| Q8_0 | blk.0.attn_q.weight | Q8_0 | 33,375,744 | 35,161,696 | 352,512 |
| Q4_K_M | blk.0.attn_q.weight | Q5_0 | 32,332,032 | 34,117,984 | 228,096 |

For each file, GGUFReader 0.17.1 agreed on the version, the 32-byte alignment, the data start at byte 1,785,952, all 37 metadata keys and complete values, and every tensor's name, dimensions, numeric type, offsets and byte length. Dimensions are in GGML order, with the contiguous dimension first. The inspector reports unfamiliar tensor formats by numeric ID and computes lengths for the formats in its block table.

## Chat turn

The GPT-2-style byte-level BPE tokenizer has 49,152 vocabulary entries and 48,900 merges. The two GGUF chat templates matched the source template exactly. With one user message, `Hello!`, and the generation prompt enabled, Jinja inserted the default system message and ended the assistant header with a newline.

```text
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
Hello!<|im_end|>
<|im_start|>assistant
```

The source tokenizer and both GGUFs under b6000 returned these 32 IDs.

```text
[1, 9690, 198, 2683, 359, 253, 5356, 5646, 11173, 3365, 3511, 308, 34519, 28, 7018, 411, 407, 19712, 8182, 2, 198, 1, 4093, 198, 19556, 17, 2, 198, 1, 520, 9531, 198]
```

ID 1 opens each role, ID 2 ends each completed message, and ID 198 encodes a newline. The template supplies the opening marker. The GGUF sets automatic BOS insertion to false. EOS and padding share ID 2, and the unknown token is ID 0.
