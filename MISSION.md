# Mission: LLM inference engines — from running models to building them

## Why
Started with a practical question — "what do I need to run Inkling 2 Mini on my laptop and Mac?" — and refused to accept "it won't run" as an answer. The goal now: understand exactly what engines like llama.cpp, Ollama, and LM Studio do under the hood, build a working inference engine myself, and eventually contribute to a real open-source engine. When the next model drops, I want to *compute* what my hardware needs instead of trusting setup guides.

## Success looks like
- Predict, before downloading any model, whether it fits on my three setups (Ryzen 7 5800H CPU, GTX 1650 4 GB, Mac M2 16 GB) and roughly how fast it generates — from bandwidth ÷ bytes, on paper.
- Explain every stage of a transformer forward pass at whiteboard level: embedding → attention → FFN → logits → sample.
- Build and benchmark a working engine — NumPy first, then C — producing coherent text from a real checkpoint.
- Navigate the llama.cpp source tree without a map; land or competently triage a first issue.
- Explain MoE routing and speculative decoding (the tech inside Inkling-class models) from first principles.

## Constraints
- Machines: Windows laptop (Ryzen 7 5800H, GTX 1650 4 GB, 16 GB RAM) and Mac M2 16 GB. Nothing bigger.
- 6–10 hours per week; lessons short and hands-on, one win each.
- Python comfortable; **C is new** — teach C gradually, refreshers woven in.
- Math comfortable — show the formulas, but always pair them with a visual.
- Prefers visual, interactive lessons: diagrams, simulators, quizzes with immediate feedback.

## Out of scope
- Training or fine-tuning models (nanoGPT is a door for later, not now).
- Datacenter serving infrastructure beyond concepts.
- Model quality, alignment, prompt-engineering topics.
- Chat UIs and apps around engines — the engine itself is the subject.
