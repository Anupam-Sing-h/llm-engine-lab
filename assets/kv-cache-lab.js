window.KvCacheLab = (function () {
  "use strict";

  const queries = [1, 1, -1, 1];
  const keys = [0, Math.LN2, Math.LN2, 0];
  const values = [2, 8, 4, 10];
  const integers = new Intl.NumberFormat("en-US");
  const decimals = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 });

  function mountTrace(el) {
    el.innerHTML = `
      <h3>Step through four positions</h3>
      <div class="widget-actions">
        <button type="button" class="ghost" data-step="-1">Previous step</button>
        <button type="button" data-step="1">Next step</button>
        <button type="button" class="ghost" data-reset>Reset trace</button>
      </div>
      <div class="table-scroll kv-scroll" tabindex="0" role="region" aria-label="Attention scores by position">
        <table>
          <caption>Attention for the current query</caption>
          <thead>
            <tr><th scope="col">Position</th><th scope="col">Key</th><th scope="col">Value</th>
              <th scope="col">Score</th><th scope="col">Weight</th><th scope="col">Weighted value</th></tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
      <p class="roundtrip" id="kv-trace-status" aria-live="polite" aria-atomic="true"></p>
    `;
    const previous = el.querySelector('[data-step="-1"]');
    const next = el.querySelector('[data-step="1"]');
    const reset = el.querySelector("[data-reset]");
    const table = el.querySelector("tbody");
    const status = el.querySelector("#kv-trace-status");
    let processed = 0;

    function render() {
      previous.setAttribute("aria-disabled", String(processed === 0));
      next.setAttribute("aria-disabled", String(processed === keys.length));
      reset.setAttribute("aria-disabled", String(processed === 0));
      const query = queries[processed - 1];
      const scores = keys.slice(0, processed).map((key) => query * key);
      const magnitudes = scores.map((score) => Math.exp(score));
      const mass = magnitudes.reduce((total, magnitude) => total + magnitude, 0);
      let output = 0;
      table.innerHTML = keys.map((key, index) => {
        if (index >= processed) {
          return `<tr><th scope="row">${index + 1}</th><td colspan="5">Future position</td></tr>`;
        }
        const weight = magnitudes[index] / mass;
        const contribution = weight * values[index];
        output += contribution;
        const current = index === processed - 1;
        const label = current ? "new" : "reused";
        return `<tr${current ? ' class="kv-current"' : ""}><th scope="row">${index + 1} · ${label}</th><td>${key.toFixed(3)}</td>
          <td>${values[index].toFixed(3)}</td><td>${scores[index].toFixed(3)}</td>
          <td>${weight.toFixed(3)}</td><td>${contribution.toFixed(3)}</td></tr>`;
      }).join("");
      const scored = processed * (processed + 1) / 2;
      const stepResult = processed === 0
        ? "Cache empty."
        : `Step ${processed} of ${keys.length}. Query ${query.toFixed(3)}. Attention output ${output.toFixed(3)}.`;
      status.textContent = `${stepResult} Total so far. K/V pairs computed ${processed}. ` +
        `K/V pairs if you replay each prefix ${scored}. Attention positions scored ${scored}.`;
    }

    function move(to) {
      if (to < 0 || to > keys.length || to === processed) return;
      processed = to;
      render();
    }

    previous.addEventListener("click", () => move(processed - 1));
    next.addEventListener("click", () => move(processed + 1));
    reset.addEventListener("click", () => move(0));
    render();
  }

  const dimensions = [
    { name: "layers", label: "Layers", max: 256 },
    { name: "heads", label: "KV heads", max: 256 },
    { name: "width", label: "Values per head", max: 512 },
    { name: "tokens", label: "Tokens per sequence", max: 1048576 },
    { name: "sequences", label: "Independent sequences", max: 128 },
    { name: "block", label: "Tokens per block", max: 1024 }
  ];
  const presets = {
    stories: { layers: 6, heads: 6, width: 48, tokens: 256, sequences: 1, block: 1, k: 32, v: 32 },
    gqa: { layers: 32, heads: 8, width: 128, tokens: 4096, sequences: 1, block: 16, k: 16, v: 16 }
  };

  function memoryInput({ name, label, max }) {
    return `<label for="kv-memory-${name}">${label}</label>
      <input id="kv-memory-${name}" type="number" min="1" max="${max}" step="1" required>`;
  }

  function formatInput(name, label) {
    return `<label for="kv-memory-${name}">${label}</label>
      <select id="kv-memory-${name}">
        <option value="32">FP32 · 32 bits</option><option value="16">FP16 or BF16 · 16 bits</option>
        <option value="8">FP8 or INT8 · 8 bits</option><option value="4">Packed 4-bit · ideal</option>
      </select>`;
  }

  function binarySize(bytes) {
    const units = ["KiB", "MiB", "GiB", "TiB", "PiB"];
    let quotient = Number(bytes);
    let unit = "";
    for (const candidate of units) {
      if (quotient < 1024) break;
      quotient /= 1024;
      unit = candidate;
    }
    const exact = bytes === 1n ? "1 byte" : `${integers.format(bytes)} bytes`;
    return unit ? `${exact} (${decimals.format(quotient)} ${unit})` : exact;
  }

  function mountMemory(el) {
    el.innerHTML = `
      <h3>Estimate cache memory</h3>
      <div class="preset-row widget-actions" aria-label="Memory presets" role="group">
        <button type="button" class="ghost" data-preset="stories">Stories15M (FP32)</button>
        <button type="button" class="ghost" data-preset="gqa">32-layer GQA (BF16)</button>
      </div>
      <div class="kv-fields">
        ${dimensions.map((dimension) => `<div>${memoryInput(dimension)}</div>`).join("")}
        <div>${formatInput("k", "Key storage")}</div>
        <div>${formatInput("v", "Value storage")}</div>
      </div>
      <p class="roundtrip" id="kv-memory-status" aria-live="polite" aria-atomic="true"></p>
      <p class="widget-note">All layers cover the full sequence. The estimate rounds K and V separately
        to whole bytes per sequence for the live payload, and per block for block-rounded storage. It excludes quantization scales,
        allocator overhead, shared prefixes, weights, and working buffers.</p>
    `;
    const fields = Object.fromEntries(
      [...dimensions.map(({ name }) => name), "k", "v"].map((name) => [
        name, el.querySelector(`#kv-memory-${name}`)
      ])
    );
    const status = el.querySelector("#kv-memory-status");

    function render() {
      const invalid = dimensions.find(({ name }) => !fields[name].validity.valid);
      if (invalid) {
        status.textContent = `Enter a whole number from 1 to ${integers.format(invalid.max)} for ${invalid.label.toLowerCase()}.`;
        return;
      }
      const { layers, heads, width, tokens, sequences, block, k, v } = Object.fromEntries(
        Object.entries(fields).map(([name, field]) => [name, BigInt(field.valueAsNumber ?? field.value)])
      );
      const scalarsPerPosition = layers * heads * width;
      const bytesPerPosition = Number(scalarsPerPosition * (k + v)) / 8;
      const reservedPositions = ((tokens + block - 1n) / block) * block;

      function packedBytes(positions) {
        const scalars = scalarsPerPosition * positions;
        return (scalars * k + 7n) / 8n + (scalars * v + 7n) / 8n;
      }

      const liveBytes = packedBytes(tokens) * sequences;
      const blockBytes = packedBytes(block) * (reservedPositions / block) * sequences;
      const byteLabel = bytesPerPosition === 1 ? "byte" : "bytes";
      status.textContent = `Live payload ${binarySize(liveBytes)}. ` +
        `Block-rounded storage ${binarySize(blockBytes)}. ` +
        `${decimals.format(bytesPerPosition)} ${byteLabel} per position before rounding. ` +
        `${integers.format((reservedPositions - tokens) * sequences)} unused positions across the allocated blocks.`;
    }

    function selectPreset(preset) {
      for (const [name, value] of Object.entries(preset)) fields[name].value = value;
      render();
    }

    for (const field of Object.values(fields)) field.addEventListener("input", render);
    el.querySelectorAll("[data-preset]").forEach((button) => {
      button.addEventListener("click", () => selectPreset(presets[button.dataset.preset]));
    });
    selectPreset(presets.stories);
  }

  const promptA = [11, 12, 13, 14, 15, 16, 21, 22, 23];
  const promptsB = {
    branch: [11, 12, 13, 14, 15, 16, 31, 32, 33],
    early: [99, 12, 13, 14, 15, 16, 31, 32, 33],
    extend: [...promptA, 31, 32]
  };

  function mountPages(el) {
    el.innerHTML = `
      <h3>Share complete prefix blocks</h3>
      <div class="kv-fields">
        <div>
          <label for="kv-pages-scenario">Request B</label>
          <select id="kv-pages-scenario">
            <option value="branch">Branch after six matches</option>
            <option value="early">Edit the first token</option>
            <option value="extend">Extend request A</option>
          </select>
        </div>
        <div>
          <label for="kv-pages-size">Tokens per block</label>
          <select id="kv-pages-size">
            <option>1</option><option>2</option><option selected>4</option><option>8</option>
          </select>
        </div>
      </div>
      <div data-pages></div>
      <p class="roundtrip" id="kv-pages-status" aria-live="polite" aria-atomic="true"></p>
      <p class="widget-note">The two requests run the same model at the same positions. Repeated P labels
        refer to the same physical block. An unused slot belongs to a block that has room for more IDs.</p>
    `;
    const scenario = el.querySelector("#kv-pages-scenario");
    const blockSize = el.querySelector("#kv-pages-size");
    const diagrams = el.querySelector("[data-pages]");
    const status = el.querySelector("#kv-pages-status");

    function render() {
      const promptB = promptsB[scenario.value];
      const size = Number(blockSize.value);
      let matching = 0;
      while (matching < promptA.length && matching < promptB.length && promptA[matching] === promptB[matching]) {
        matching++;
      }
      const shared = Math.floor(matching / size);
      const pagesA = Math.ceil(promptA.length / size);
      const pagesB = Math.ceil(promptB.length / size);
      const physical = pagesA + pagesB - shared;
      const used = promptA.length + promptB.length - shared * size;
      const capacity = physical * size;

      function diagram(prompt, name, count, offset) {
        const cards = Array.from({ length: count }, (_, index) => {
          const isShared = index < shared;
          const id = isShared ? index : offset + index;
          const slots = Array.from({ length: size }, (_, slot) => {
            const token = prompt[index * size + slot];
            return token === undefined
              ? '<li class="kv-unused"><span class="kv-sr">Unused</span><span aria-hidden="true">–</span></li>'
              : `<li>${token}</li>`;
          }).join("");
          return `<li class="kv-page${isShared ? " kv-shared" : ""}">
            <strong>Block ${index + 1} → P${id + 1}</strong>
            <span>${isShared ? "Shared" : "Private"}</span>
            <ol class="kv-slots" aria-label="Token IDs">${slots}</ol>
          </li>`;
        }).join("");
        return `<h4>Request ${name}</h4><ol class="kv-pages" aria-label="Request ${name} logical blocks">${cards}</ol>`;
      }

      diagrams.innerHTML = diagram(promptA, "A", pagesA, 0) + diagram(promptB, "B", pagesB, pagesA - shared);
      status.textContent = `Matching prefix ${matching} tokens. Complete shareable blocks ${shared} ` +
        `(${shared * size} reusable tokens). Physical blocks ${physical} with sharing, ` +
        `${pagesA + pagesB} without. ${used} occupied slots out of ${capacity}, ${capacity - used} unused.`;
    }

    scenario.addEventListener("change", render);
    blockSize.addEventListener("change", render);
    render();
  }

  return { mountTrace, mountMemory, mountPages };
})();
