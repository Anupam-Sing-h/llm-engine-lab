# Teaching notes (scratchpad)

User preferences and working notes for designing lessons. Update as new preferences emerge.

## How to teach this user
- **Beginner on engines and C; never a beginner on thinking.** Define every engine/low-level term at first use. Do not over-simplify math — they're comfortable with it; show formulas alongside visuals.
- **Python: comfortable. C: new.** Reuse their Python instincts; introduce C constructs just-in-time with short syntax refreshers, never a front-loaded C course.
- **Visuals are the default, not a garnish.** Every important concept gets a diagram or interactive widget before it gets paragraphs of prose.
- **Quizzes:** all answer options the same word count (per the teach skill) so formatting gives no clues; feedback immediate.
- **Lessons map to curriculum phases.** Each lesson footer links its phase doc; the phase exit criteria in ROADMAP.md still govern progression. Lesson numbering is independent of phase numbering.
- **6–10 h/week.** One lesson ≈ 15–25 min + a hands-on drill. Alternate lesson days with lab days (Phase 1 build/run work).
- **Spacing and retrieval:** every quiz says "retry the misses tomorrow"; later lessons begin with 2–3 retrieval questions from earlier lessons.

## Workspace decisions
- Workspace root: this folder (`llm-engine-lab`). The `phase-*` folders are the syllabus; `lessons/` is the interactive guided layer; `LOG.md` stays their own reflection log (separate from `learning-records/`, which is my ZPD record).
- The user's original Inkling-2-Mini question is a recurring motivational hook — anchor worked examples to it (MoE, quants, bandwidth) and to their three machines.

## Open threads / to watch
- If the C-newcomer gap shows up during Phase 1 exercises, insert a "reading C for Python people" mini-lesson before Phase 4 (the C port).
- Lesson 0002 candidate: the tokenizer (matches Phase 2 doc 01 + Karpathy's tokenizer video).
- Their GTX 1650 + iGPU machine means the offload lesson can use their own measured `-ngl` sweep — collect those numbers when Phase 5 starts.
