# Build the LLM Engine Lab course with 6.2 Sol

Open this repository in a chat using 6.2 Sol and paste the **first prompt** below. It starts with a real checkpoint compatibility problem. Once the baseline works, the **continue prompt** selects the next unfinished assignment. For learning sessions, use the **tutor prompt**.

The [roadmap](ROADMAP.md) defines the learning sequence, exercises, and exit criteria. This guide defines the order for producing the course. Sol can prepare teaching materials and verify reference solutions. The learner writes their own solutions and supplies their own measurements.

## First prompt

```text
Work in this LLM Engine Lab repository. Read ROADMAP.md and SOL-HANDOFF.md.
Start assignment R, the FP32 reference repair. Inspect the current files and
existing evidence first. Carry out the repair, exercise the documented entry
points, and record what you observed using the handoff format in this guide.
Preserve my work in student starter files. Give me the exact next assignment.
```

## What already exists

| Material | How to use it |
| --- | --- |
| [Mission](MISSION.md), [teaching preferences](NOTES.md), [log](LOG.md), [learning records](learning-records/0001-baseline-established.md) | Use the mission and preferences when writing. Add learner progress only when the learner demonstrates it. Keep author verification in the assignment ledger below. |
| [Course home](index.html), six numbered lessons, one attention walkthrough, and CPU labs | Inspect the existing pages, controls, exercises, and tests before adding a page. Keep their URLs. Other roadmap units may use a chapter, a code lab, or a walkthrough. |
| [Phase 1 exercises](phase-1-read-llama2c/03-exercises.md), [Phase 3 project](phase-3-build-numpy/README.md), [C port](phase-4-port-to-c/README.md) | The student and reference implementations have different roles. Preserve unfinished exercises and any existing learner edits. Put answer keys and generated reference values in the reference or test area. |
| [Production labs](phase-5-real-features/README.md), [upstream contribution guide](phase-6-contribute/README.md), [sources](RESOURCES.md) | Verify flags, paths, quantization formats, hardware support, and model-file claims against named versions when implementing each assignment. |

## Assignment ledger

The ledger began on 3 December 2026. Record the last verified unit, its evidence, and the first unfinished check when an assignment spans chats. These entries track course material and reference runs. Record learner exercises separately.

| Assignment | Depends on | Units | Status and next action |
| --- | --- | --- | --- |
| R · Repair reference | Existing Phase 1 first run | Author prerequisite | Verified on 3 December 2026. The Phase 1 C CLI and Phase 3 reference checks passed on WSL CPU, including header, fixed-ID logits, tokenizer IDs, and greedy generation. [Verification record](phase-3-build-numpy/tests/RESULTS.md). |
| A · First run and reading C | R | 0.1–0.3, 1.1–1.3 | CPU acceptance verified on 3 December 2026. Earlier WSL CPU runs covered the first run and row-major exercise. Native Windows TinyCC verified both embedding entries, both prompt boundaries, and byte-for-byte equality of each C trace and replay. Keyboard navigation from the course home passed. [Fresh C evidence](phase-1-read-llama2c/FIRST-RUN-RESULTS.md#fresh-c-verification-on-windows-cpu) · [Row-major run](labs/row-major/RESULTS.md) · [Apple silicon first run pending](phase-1-read-llama2c/FIRST-RUN-RESULTS.md#apple-silicon-first-run). |
| B · Core labs and Lessons 0005–0006 | A | 2.1–2.5 | Verified on 3 December 2026. Audited Lessons 0002–0004, measured 14 warm requests per prompt length in the pinned Stories15M C runner, then checked the bandwidth and one-vector int8 lab on Windows CPU. Course home and Lessons 0005–0006 passed touch navigation and controls at 360 px and 412 px. [Audit](phase-2-core-concepts/CORE-LABS-RESULTS.md) · [Timing evidence](labs/0005-prefill-decode/RESULTS.md) · [Unit 2.5 evidence](labs/0006-bandwidth-quantization/RESULTS.md). |
| C · NumPy build path | B | 3.1-3.4 | M0–M7 author checks passed on 3 December 2026. [M0–M3](phase-3-build-numpy/STEPS.md) verified the checkpoint and weight tying, the math helpers, the layer-zero Q projection, and RoPE with the inclusive cache prefix. [M4](phase-3-build-numpy/STEPS.md#m4--compare-all-logits) matched 416,000 logits within `5.54e-5` and the ordered top five at all 13 positions. [M5](phase-3-build-numpy/STEPS.md#m5--match-the-tokenizer) matched six prompts and rejected a rightmost-merge tie. [M6](phase-3-build-numpy/STEPS.md#m6--generate-and-sample) matched C greedy IDs on five cases, including a 256-position context, and repeated all 15 stochastic selections with seed 42. [M7](phase-3-build-numpy/STEPS.md#m7--measure) compared 2 and 37 prompt IDs with eight generated IDs and seven measured repeats each. It also localized the SiLU fault to the first FFN gate at position 0 and matched C's eight greedy IDs on a held-out prompt. |
| D · C port and profiling | C | 4.1–4.3 | The C loader and FP32 replay have documented parity checks. The WSL run compared an FP32 loop change and grouped int8 with the baseline. The full cross-engine speed table is still open. [C checks](phase-4-port-to-c/README.md) · [Measurements](LOG.md#phase-4--c-engine). |
| E · Files, quants, hardware | D | 5.1–5.4 | The GGUF inspector, Q8_0 comparison, and Ryzen CPU and GTX Vulkan sweeps have evidence. Run the Metal sweep and the prepared MLX-LM prefix experiment when the M2 is available. [Phase 5 log](LOG.md#phase-5--smollm2-on-the-ryzen-and-gtx) · [M2 procedure](phase-5-real-features/mlx.md). |
| F · Modern architectures and serving | E | 5.5–5.6 | The log has worked attention, routing, draft verification, and two-request KV page traces. [Architecture traces](LOG.md#55--attention-routing-and-draft-verification) · [Page trace](LOG.md#56--five-physical-kv-pages). |
| G · Capstone and contribution | F | 6.1–6.3 | The [SmolLM2 fit probe](LOG.md#fit-at-4096-positions-and-the-phase-6-question) checks the GTX budget against runtime allocations. The [Vulkan offload investigation](phase-6-contribute/vulkan-offload.md) records the b6000 output-layer comparison. The exact Inkling artifact worksheet and portfolio remain open. |
| X · Electives and release updates | Prerequisite in the elective row | Selected elective | On demand. Choose one question or release per assignment. |

### R · Establish the FP32 reference

1. Read the [first-run instructions](phase-1-read-llama2c/01-first-run.md), [milestones](phase-3-build-numpy/STEPS.md), [reference engine](phase-3-build-numpy/reference/nano_engine.py), and [verification protocol](phase-3-build-numpy/tests/README.md). Compare them with the upstream [FP32 runner](https://github.com/karpathy/llama2.c/blob/master/run.c) and [quantized runner](https://github.com/karpathy/llama2.c/blob/master/runq.c).
2. Record an upstream commit, exact checkpoint and tokenizer sources, SHA-256 digests, compiler flags, and invocation. Use the legacy Stories15M FP32 file and its matching tokenizer. Keep large downloads outside the repository. Capture reference output from the compiled upstream runner.
3. Check the seven-int legacy header, weight tying, tensor layout, vocabulary format, dummy prefix and byte fallback, scored merges, rotary frequencies, and SiLU gate. The [verification record](phase-3-build-numpy/tests/RESULTS.md) captures the original loader failure on dimension 288. Audit the sampler, CLI arguments, prompt step count, and context boundary while exercising the complete path.
4. Update the reference implementation, starter contracts, and affected instructions in Phases 0–4 together. Search for stale claims about int8 in upstream FP32, magic/header size, vocabulary filenames, GELU, and an expected divergence after 5–15 tokens. Preserve learner code when changing starter contracts. Make the exact reproduction commands work from their documented directories.
5. Export reference values for fixed IDs at position zero and a later position. Compare all vocabulary logits on the same IDs before testing the tokenizer or generator. Capture exact IDs for leading whitespace and non-ASCII prompts. Record the cosine, maximum absolute error, and first mismatching token if any. Derive an elementwise tolerance from observed FP32 runs and document its rationale.

**Acceptance.** Run both CLIs on the same real checkpoint and deterministic prompt. Read back the header, input IDs, full-vector comparison, and greedy output. Include a regression check that would catch at least one of the original loader, tokenizer, or activation errors. A synthetic header is enough to isolate the original loader failure. Full reference verification requires the real checkpoint. If that artifact is unavailable, record its identity and the pending comparison.

### A–G · Build the teaching materials

Use each row as a phase-specific prompt in a fresh chat by prefixing it with “Read ROADMAP.md and SOL-HANDOFF.md, then carry out the following assignment.” Each assignment can be resumed at a single roadmap unit.

| Assignment | Directions for Sol | What to verify before recording completion |
| --- | --- | --- |
| A | Walk the existing Windows CPU setup and first run. Add a Mac CPU start where needed. Teach pointers and strides with the same tiny matrix in Python and C. Link the generation loop, attention walkthrough, and probe in study order. Keep the ten existing exercises, identifying which probes are reused later. | Run the documented CPU command on an available host, inspect the continuation, and compare a predicted offset with a printed value. Check that a learner can find the probe instructions from the course home. |
| B | Map the tokenizer, sampling, and cache labs to units 2.1–2.3. Fill genuine gaps. Build Lesson 0005 with a timing diagram and a runnable lab, followed by the bandwidth and one-vector quantization exercise. | Drive the existing cache example. For 0005, time at least two prompt lengths with fixed generated-token count. Show how token boundaries are counted, how the code attributes the first generated token, and how a warm run differs from model loading. |
| C | Walk M0–M7 using a scratch learner copy and the reference repaired in R. Provide inputs, expected quantities, and a runnable check for each milestone. Introduce pre-tokenized inputs before end-to-end parity. Place progressive hints beside the relevant milestone. | Run the fixed and held-out prompts. Introduce one cache indexing or activation mistake in the scratch copy and show which check detects it. Verify that the starter still leaves the learner the implementation work. |
| D | Build the portable C project teaching path. Supply a minimal starter, a reference or fixtures for checking, compile instructions, FP32 comparisons, profiling, and grouped int8. Introduce ownership, bounds, accumulator width, and cleanup at the point of use. | Compile, run the generator, replay C/NumPy parity, exercise an input error, and read back a profile. Benchmark the same workload before and after one change. Attribute the upstream FP32 and quantized variants correctly. |
| E | Teach GGUF inspection, chat-template IDs, Q8_0 blocks, and a four-bit artifact. Add controlled CPU, GTX, and M2 experiments and a prompt-cache lab. Start with a preflight that reports the selected backend and available memory. | Compare an inspector result and decoded block with upstream. Run at least the available local path. Record separate evidence for each device and commands for the hardware owner where access is pending. A CPU run cannot establish GPU performance. |
| F | Build small, offline traces for hybrid attention state, MoE routing, draft verification, and a two-request scheduler. Link each trace to one current engine or model config. Show cache sharing, divergence, and eviction with explicit page ownership. | Hand-check token acceptance and expert counts. Replay the scheduler with unequal request lengths, verify generated outputs against independent request execution, and account for freed pages. Explain prefill savings and decode cost separately. |
| G | Prepare the Inkling fit worksheet and a completed example using a named artifact. Add a contribution exercise based on an observed runtime result. Align phase indexes, home navigation, and the README with what now exists. | Recompute one memory budget independently. Trace a code path in a pinned upstream revision. Reproduce the investigated behavior with the recorded command and check links from course home through the capstone. Keep external submission a separate user decision. |

## Lesson and measurement conventions

**A lesson has one question the learner can settle.** Open with a prediction, show one diagram or worked numerical example, then change one input. Provide the exercise, a way to check it, and a prompt to explain any discrepancy. End with two short retrieval questions and a link to the next available activity. A 20–60 minute core with an optional 1–2 hour build fits the learner's preferences. Split a lesson when it requires two independent implementations.

**Use the existing course structure.** Expand the relevant phase chapter for instructions. Put an interactive page in `lessons/` when manipulating a parameter or stepping a trace teaches the concept. Keep reusable browser behavior in `assets/` and standalone learner exercises in `labs/` or the existing phase project. Reuse the course CSS, navigation, and quiz behavior. Link the lesson from its phase and course home when it works. Drive each new interaction at a narrow and a desktop width, check keyboard operation, and inspect its numerical result.

**Make comparisons reproducible.** Save engine commit, model revision, artifact hash or exact filename and size, tokenizer, backend, device, quantization, thread count, context depth, prompt and generated token counts, and cache state. Record the command and units. Warm the configuration, repeat timed runs, and report the median and spread with the run count. Tag an estimate, simulated result, or missing device explicitly. Use `llama-bench` for isolated prompt processing and generation. Measure user-visible first-token latency through a streaming entry point or a timestamped generation loop with defined start and end events. [llama-bench documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench)

**Keep the example small enough to reproduce.** CPU is the baseline. Use a supported CUDA build for the GTX experiments and Metal or MLX-LM for the M2 exercises. Verify backend availability on the installed build. Keep the GGUF cross-device comparison on the same artifact. Label MLX conversion differences in any comparison. For model-fit questions, include runtime headroom, cache dtype, context, and batch size. [llama.cpp build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) · [MLX-LM prompt caching](https://github.com/ml-explore/mlx-lm#long-prompts-and-generations)

**Verify changing details against primary sources.** Add the date, version or commit, source, and claim to the existing resource list when a lesson relies on it. Use the actual artifact metadata to settle a sizing question. [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) · [Chat template documentation](https://huggingface.co/docs/transformers/en/chat_templating) · [Cache strategies](https://huggingface.co/docs/transformers/en/kv_cache)

## Prompts for the rest of the course

### Continue authoring in a fresh chat

```text
Read ROADMAP.md and SOL-HANDOFF.md in this repository. Select the first
unfinished core assignment whose prerequisites have evidence. Inspect its
files and previous handoff. Implement it unit by unit using the directions,
lesson conventions, and acceptance checks in those documents. Reuse working
lessons and protect my exercise solutions. Run the real entry points available
here. Update the ledger with the evidence and any device-specific checks
still pending. End with the next assignment or exact resume unit.
```

### Build through the whole core in order

```text
Use ROADMAP.md and SOL-HANDOFF.md to finish authoring the core course.
Start at the first unfinished assignment and continue through G in dependency
order. Verify each assignment and update its ledger row before advancing.
If a particular device or artifact is unavailable, record what remains
unverified, complete independent work, and preserve the exact resume point.
Keep the electives on demand. Deliver the learner-facing course, runnable
labs, reference checks, and a report of what you actually verified.
```

### Teach me the next unit

```text
Use ROADMAP.md, NOTES.md, and my demonstrated work to choose the next unit.
Teach one exercise on my available hardware. Start with a prediction I can
make, then give me a small example to run or change. Wait for my answer
before showing the solution. If I get stuck, give one hint about the first
step where my reasoning differs. Finish with a changed input I can solve
without the walkthrough. Record only the learning I actually demonstrate.
```

### Review an assignment

```text
Independently review the latest completed assignment against ROADMAP.md and
SOL-HANDOFF.md. Follow its learner entry point, run its example, and inspect
the result. Check factual claims against the pinned source, test one changed
input, and look for answers leaked into learner starters. Report findings by
severity with the file, observed result, and correction. Distinguish verified
paths from checks that still need my GTX or M2.
```

### Explore one new release

```text
Use the electives in ROADMAP.md and my current phase to choose one relevant
recent inference-engine or model release. Check the publisher's release notes,
source, or model card and record its date and revision. Pick one claim I can
test on my hardware or from published metadata. Compare it with the pinned
baseline, give me a 60–90 minute exercise, and identify which lesson, if any,
needs updating. Record measured results only for paths actually exercised.
```

## End-of-assignment handoff

Update the assignment row with its status, verified units, and a relative link to the existing lab, fixture, or verification record. In the chat, report what changed, the command or learner action used, the observed value, and the exact next unit. When a hardware check is pending, include the command, required device, and expected measurement fields. The next chat should be able to resume from the repository alone.
