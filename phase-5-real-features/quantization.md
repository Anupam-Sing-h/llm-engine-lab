# 5.2 Quantization

## Q8_0 block and dot product

Each Q8_0 block stores a little-endian FP16 scale followed by 32 signed int8 codes. That is 34 bytes per block, or 8.5 bits per weight including the scale. For FP32 activations, the C loop multiplies each activation by its code, sums the products, then multiplies the block sum by the scale. It adds those scaled sums across the row. [llama.cpp b6000 quantization source](https://github.com/ggml-org/llama.cpp/blob/4762ad7316dcdec20016ab5985fb46a27902204d/ggml/src/ggml-quants.c)

[q8_block.c](q8_block.c) decoded every value exactly like `dequantize_row_q8_0` in the b6000 `ggml-base.dll`. [compare_quant.py](compare_quant.py) also called the Q8_0 dot kernel through `ggml_get_type_traits_cpu` in `ggml-cpu-x64.dll`. The repeating FP32 activations are multiples of 1/8, so packing them into Q8_0 with a scale of 1/8 preserves every value exactly. The C and upstream CPU dots were identical on these inputs. Both agreed within `rtol=1e-6, atol=1e-7` with a separate FP64 sum using the upstream-decoded weights. The C program also rejected a truncated block. [b6000 CPU kernel interface](https://github.com/ggml-org/llama.cpp/blob/b6000/ggml/include/ggml-cpu.h#L96-L109)

| Input | Blocks | Max decode error | C dot | ggml CPU dot | FP64 reference dot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Signed codes with positive, negative, subnormal and zero scales | 4 | 0 | -31.18750763 | -31.18750763 | -31.18750744 |
| `token_embd.weight` row 0 in each GGUF | 18 | 0 | 3.654886484 | 3.654886484 | 3.654886603 |

## Stored weights versus BF16

Both files contain 272 tensors and 134,515,008 stored weights. The verifier maps GGUF tensor names and dimensions to the original safetensors, applies the converter's query/key row permutation, and decodes each stored weight using its tensor type. It computes errors against the corresponding BF16 values, pooling across all weights. File bits per weight include the GGUF header, metadata and padding. Payload bits per weight count only tensor bytes, including quantization scales. [Pinned GGUF files](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c), [Pinned BF16 source](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac), [llama.cpp Llama converter](https://github.com/ggml-org/llama.cpp/blob/4762ad7316dcdec20016ab5985fb46a27902204d/convert_hf_to_gguf.py#L1781-L1787)

| GGUF variant | File bytes | Payload bytes | File bits/weight | Payload bits/weight | Mean absolute error | RMSE | Max absolute error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 144,811,360 | 143,025,408 | 8.612354 | 8.506138 | 0.000839540269 | 0.00104453645 | 0.0356445312 |
| Q4_K_M | 105,454,432 | 103,668,480 | 6.271683 | 6.165467 | 0.00554086674 | 0.00797822735 | 0.392578125 |

| Tensor type | Q8_0 tensors | Q8_0 weights | Q4_K_M tensors | Q4_K_M weights |
| --- | ---: | ---: | ---: | ---: |
| F32 | 61 | 35,136 | 61 | 35,136 |
| Q4_K | 0 | 0 | 16 | 14,155,776 |
| Q5_0 | 0 | 0 | 166 | 78,077,952 |
| Q6_K | 0 | 0 | 14 | 12,386,304 |
| Q8_0 | 211 | 134,479,872 | 15 | 29,859,840 |

This Q4_K_M file uses Q5_0 for most of its weights and saves 27.2% of disk space relative to the Q8_0 file. Its weight RMSE is 7.64 times as high. A Q4_K block itself packs 256 four-bit codes, eight pairs of six-bit scale and minimum multipliers, and two FP16 factors into 144 bytes, or 4.5 bits per weight. [llama.cpp Q4_K decoder](https://github.com/ggml-org/llama.cpp/blob/4762ad7316dcdec20016ab5985fb46a27902204d/ggml/src/ggml-quants.c#L1209-L1227)

## Reproduce on Windows

Put the two pinned GGUFs, `model.safetensors` and `config.json` in `$phase5Cache`. Extract the [b6000 Vulkan x64 release](https://github.com/ggml-org/llama.cpp/releases/tag/b6000) into its `b6000` subdirectory. The verifier used MinGW GCC 6.3.0, Python 3.13 and NumPy 2.3.1.

```powershell
$phase5Cache = "$env:LOCALAPPDATA/llm-engine-lab-phase5"
$phase5Python = (Get-Command python -CommandType Application).Source  # Or set the path to Python 3.13.
gcc -std=c11 -O2 -Wall -Wextra -Werror phase-5-real-features/q8_block.c -o .phase5-q8-block.exe
& $phase5Python -B phase-5-real-features/compare_quant.py $phase5Cache .phase5-q8-block.exe "$phase5Cache/b6000/ggml-base.dll"
Remove-Item -LiteralPath .phase5-q8-block.exe
```
