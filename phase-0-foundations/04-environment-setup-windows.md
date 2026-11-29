# 04 — Environment setup (Windows)

Two viable setups. Pick **Option A (WSL2)** — the whole ecosystem (llama.c code, tutorials, build instructions) assumes a Unix shell, and Phase 4–5 tooling is smoother there. Option B (native MSVC) is the fallback if WSL is not allowed on your machine.

Everything in this lab runs offline after one-time downloads.

## Option A — WSL2 (recommended)

From PowerShell (admin):

```powershell
wsl --install -d Ubuntu
# reboot when prompted, create your Ubuntu user
```

Inside Ubuntu:

```bash
sudo apt update
sudo apt install -y build-essential python3 python3-pip python3-numpy git curl
gcc --version        # expect 11 or 12+
python3 -c "import numpy; print(numpy.__version__)"
```

Get the lab files into WSL by cloning/copying this folder under the WSL home (`~/llm-engine-lab`) — or access it via `/mnt/c/Assigment/llm-engine-lab`. **Working on the `/mnt/c` path is slower** (Windows filesystem bridge); prefer copying into `~`.

### Verify the toolchain (the Phase 1 entry ticket)

```bash
mkdir -p ~/src && cd ~/src
git clone https://github.com/karpathy/llama2.c
cd llama2.c
gcc -O2 -o run run.c -lm
ls -la run        # ~100 KB binary — your first engine
```

You can't run it yet (needs weights — Phase 1 doc 01 downloads them), but a successful compile means gcc, headers, and libm all work.

## Option B — Native Windows (MSVC)

1. Install **Visual Studio 2022 Community** with the "Desktop development with C++" workload.
2. Install **Python 3.11+** from python.org, then `pip install numpy`.
3. From a "Developer PowerShell for VS 2022":

```powershell
git clone https://github.com/karpathy/llama2.c
cd llama2.c
cl /O2 run.c
```

`run.c` is plain C (stdio, stdlib, math) and builds without POSIX shims. If MSVC complains about something, note it in LOG.md — a portability wrinkle is a real lesson, not a failure.

## One-time model download

Weights come from Hugging Face: `karpathy/tinyllamas`. Browse to the repo files page and download two files (curl from WSL shown; any browser also fine — just move them into the WSL home):

```bash
mkdir -p ~/models && cd ~/models
# stories15M.bin  (~60 MB, fp32) — the reading/build model
curl -L -O https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
# vocab.bin — the tokenizer file (also named tok*.bin in some listings; take the vocab one)
curl -L -O https://huggingface.co/karpathy/tinyllamas/resolve/main/vocab.bin
ls -la
```

If a filename differs in the repo listing (check the Files tab), download the stories15M and the vocab/tokenizer file you see there — the sizes above are the sanity check.

Also grab the two bigger siblings now (optional but free): `stories42M.bin` (~170 MB) and `stories110M.bin` (~440 MB). They use the *same* vocab file and let you feel the bandwidth formula change with model size in Phase 1.

## Editor

VS Code with the **WSL extension** gives you a native-quality editor over the Ubuntu filesystem. Open the folder from WSL with `code .` after installing the extension. Any editor works — the lab is text files and a terminal.

## GPU notes (only for Phase 5 — skip now)

- **GTX 1650:** install the NVIDIA driver (you have it), and for Phase 5 install the **CUDA Toolkit** and use WSL's CUDA passthrough (WSL2 supports GPU compute on recent drivers) or native MSVC + CUDA. Don't set this up yet; do it when you reach `phase-5-real-features/03-gpu-offload.md`.
- **Mac M2 path:** for the parallel track, `xcode-select --install`, `brew install python git`, `pip install numpy mlx-lm`. The M2 joins the lab in Phase 5/6 (Metal/MLX), where its unified memory makes it the better machine for the offload exercises.

## Deliverable

In LOG.md, record:

- Which option you chose, and the exact versions of gcc/cl, python, numpy.
- The compile command you used for `run.c`, and the SHA or size of the binary.
- Sizes of the downloaded model files (sanity: stories15M.bin ≈ 60 MB).

Do not proceed to Phase 1 until `run` compiles. That binary is the lab's patient; everything else is vivisection.
