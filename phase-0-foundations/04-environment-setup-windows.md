# 04 · Set up the CPU runner

Use Ubuntu under WSL2 on Windows or Terminal on macOS. For native Windows, use the MSVC instructions below. The Stories15M run works offline after you download the source and checkpoint.

## Windows with Ubuntu under WSL2

If you need Ubuntu, open PowerShell as administrator and run `wsl --install -d Ubuntu`. Restart if prompted and complete Ubuntu's user setup.

Inside Ubuntu, install the build tools.

```bash
sudo apt update
sudo apt install -y build-essential git curl
```

Continue to [build and download](#build-and-download-in-wsl-or-macos) in the Ubuntu shell.

## macOS with Apple Clang

Open Terminal. If `xcode-select -p` reports that the developer tools are missing, run `xcode-select --install` and complete the installation dialog. [Apple Command Line Tools instructions](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools)

Run `clang --version`. Then use the build below with `cc`, which invokes Apple Clang on macOS.

## Build and download in WSL or macOS

The commands place the upstream checkout in `~/src/llama2.c` and the model in `~/models`. If you already have the checkout at the pinned commit, build in that directory and reuse the verified checkpoint.

```bash
mkdir -p "$HOME/src" "$HOME/models"
git clone https://github.com/karpathy/llama2.c "$HOME/src/llama2.c"
cd "$HOME/src/llama2.c"
git checkout --detach 350e04fe35433e6d2941dce5a1f53308f87058eb
cc --version
cc -O2 -ffp-contract=off -o run run.c -lm
curl -fL -o "$HOME/models/stories15M.bin" https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.bin
```

The checkout includes the matching `tokenizer.bin`. Use `sha256sum` in WSL or `shasum -a 256` on macOS to check `"$HOME/models/stories15M.bin"` and `tokenizer.bin`. Compare both digests with the [FP32 verification record](../phase-3-build-numpy/tests/RESULTS.md). Then [run TinyStories](../phase-1-read-llama2c/01-first-run.md#generate-the-first-story).

## Native Windows with MSVC

Install Visual Studio with the **Desktop development with C++** workload. Open its Developer PowerShell.

```powershell
New-Item -ItemType Directory -Force -Path "$HOME/src","$HOME/models" | Out-Null
git clone https://github.com/karpathy/llama2.c "$HOME/src/llama2.c"
Set-Location "$HOME/src/llama2.c"
git checkout --detach 350e04fe35433e6d2941dce5a1f53308f87058eb
cl /O2 /fp:precise /Fe:run.exe run.c win.c
curl.exe -fL -o "$HOME/models/stories15M.bin" https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.bin
Get-FileHash "$HOME/models/stories15M.bin", "tokenizer.bin" -Algorithm SHA256
```

Compare the digests with the [FP32 verification record](../phase-3-build-numpy/tests/RESULTS.md). Then [run TinyStories](../phase-1-read-llama2c/01-first-run.md#generate-the-first-story).

## Python for later labs

The next exercises use Python 3. Phase 3 also needs NumPy. In Ubuntu, install `python3` and `python3-numpy` with `apt`. On Windows or macOS, use a Python environment with NumPy installed. Check it with `python3 -c "import numpy; print(numpy.__version__)"`. In PowerShell, substitute `py -3` if you use the Windows Python launcher.

Record your OS, compiler version, build command, and the model and tokenizer digests in [LOG.md](../LOG.md). Add the prompt, run command, and observed output from the first run.
