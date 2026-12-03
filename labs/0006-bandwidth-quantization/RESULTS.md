# Unit 2.5 author verification

On 3 December 2026, ran on the Ryzen 7 5800H CPU under Windows 11 x64 (build 26300), with Python 3.12.7 and NumPy 1.26.4. From the repository root:

```powershell
$python = "$HOME/anaconda3/python.exe"
& $python -c "import numpy,platform; print(platform.platform(),numpy.__version__)"
& $python labs/0006-bandwidth-quantization/lab.py
```

The nine copy samples in GB/s were `23.754, 22.773, 24.024, 20.903, 22.465, 25.933, 24.954, 23.208, 24.585` after two warmups. Median **23.754 GB/s**, range **20.903–25.933 GB/s**. Each timed call copied a pre-touched 64 MiB source to a pre-touched destination. The rate counts 128 MiB of logical traffic per call.

| Visible positions | Dense reads (B/token) | KV reads (B/token) | Estimated tokens/s |
| ---: | ---: | ---: | ---: |
| 16 | 60,751,872 | 221,184 | 389.58 |
| 256 | 60,751,872 | 3,538,944 | 369.47 |

KV reads grew 16-fold, while dense reads stayed fixed. The copy-based estimates are far above the 15.62 and 17.18 tokens/s warm decode medians from [Unit 2.4](../0005-prefill-decode/RESULTS.md#warm-requests). The workloads and context lengths differ. The copy uses an optimized contiguous path, and the pinned C runner performs scalar FP32 dot products, attention, sampling, and output. The model assumes the counted reads can sustain the measured copy rate and skips other work. These measured copy rates and derived token-rate estimates describe separate workloads.

| Group | Scale | Signed codes | Maximum absolute error | RMSE |
| --- | ---: | --- | ---: | ---: |
| Final weight `1` | 0.007874016 | `[-127, -64, 13, 64, 127]` | 0.003937008 | 0.002704813 |
| Final weight `8` | 0.062992126 | `[-16, -8, 2, 8, 127]` | 0.025984252 | 0.012395011 |

The original 20-byte group became a 9-byte teaching payload in both cases. The restored value at `0.1` changed from `0.102362` to `0.125984`. The final weight reconstructed as `1.000000` and `8.000000`, respectively.

An independent Python check matched the byte counts and exact error fractions `1/254` and `33/1270`, exercised the signed half-step rounding, and verified zero codes and reconstruction for an all-zero group.

## Browser verification

Playwright drove Chrome 158.0.8127.91 with Pixel 7 touch emulation at 412 × 839, an additional touch viewport at 360 × 800, and desktop keyboard input at 1100 × 850. It served the current checkout under the course URLs. The course home and both lessons fit every viewport. The guided-lesson links, Lesson 0005’s short and long presets, the exercise disclosures, quiz answers and resets, the link to Lesson 0006, the chapter link back, and the terminal lab link passed.

At 20 GB/s, the context selector changed the estimate from 328.01 to 311.09 tokens/s and the KV payload from 221,184 to 3,538,944 bytes. The bandwidth input rejected zero and recalculated for 23.754 GB/s. The outlier checkbox produced the same signed codes and error values as Python. Touch activated the controls on the mobile profiles. Tab, Enter, and Space did so on desktop. All 34 existing Python tests and both Node tokenizer suites passed, including the course link checks.
