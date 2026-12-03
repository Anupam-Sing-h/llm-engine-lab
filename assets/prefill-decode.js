(function () {
  const presets = document.getElementById("timing-presets");
  const buttons = presets.querySelectorAll("button[data-prompt]");
  const fields = document.querySelectorAll("[data-timing-field]");
  const counts = document.getElementById("timing-counts");
  const examples = {
    short: { prompt: "“Once”", count: 2, first: 2501 },
    long: { prompt: "the story prefix", count: 37, first: 2296 }
  };
  const generated = 8;

  presets.hidden = false;
  presets.addEventListener("click", function (event) {
    const button = event.target.closest("button[data-prompt]");
    if (!button) return;

    const example = examples[button.dataset.prompt];
    const values = { ...example, last: example.count - 1 };
    fields.forEach(function (field) {
      field.textContent = values[field.dataset.timingField];
    });
    const decodeForwards = generated - 1;
    const totalForwards = example.count + decodeForwards;
    counts.textContent = `${example.count} prompt forwards + ${decodeForwards} decode forwards = ${totalForwards} forwards for ${generated} new IDs.`;

    buttons.forEach(function (preset) {
      const selected = preset === button;
      preset.setAttribute("aria-pressed", selected);
      preset.classList.toggle("ghost", !selected);
    });
  });

  LabQuiz.mount(document.getElementById("timing-warmup"), [
    {
      q: "What does a forward pass produce for the sampler?",
      options: ["One score per head", "One score per token", "One score per character", "One score per layer"],
      correct: 1,
      why: "Each vocabulary entry gets a logit. The sampler uses those scores to select a single ID."
    },
    {
      q: "What does cached attention reuse from earlier positions?",
      options: ["Their queries and logits", "Their logits and probabilities", "Their queries and scores", "Their keys and values"],
      correct: 3,
      why: "The newest query scores the cached keys and mixes the cached values."
    }
  ]);

  LabQuiz.mount(document.getElementById("timing-quiz"), [
    {
      q: "The prompt has 12 IDs including BOS and the reply has five generated IDs. How many forwards follow the first output?",
      options: ["Three more forward passes", "Four more forward passes", "Five more forward passes", "Twelve more forward passes"],
      correct: 1,
      why: "The last prompt forward gives the first output. Four more outputs need four more forwards."
    },
    {
      q: "Which interval measures warm time to first token?",
      options: ["Request start to first flush", "First flush to last flush", "Model mapping to setup end", "First forward to last logits"],
      correct: 0,
      why: "The clock starts before encoding the prompt and stops after the first new token's text is flushed."
    }
  ]);
})();
