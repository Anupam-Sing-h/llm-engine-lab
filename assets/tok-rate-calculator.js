/* tok-rate-calculator.js — the Lesson 0001 prediction machine.
   Decode estimate: bandwidth in GB/s divided by GB of active weights per token. */

window.TokRateCalc = (function () {
  var MACHINES = [
    { id: "cpu",     label: "Laptop CPU — Ryzen 7 5800H (DDR4-3200, dual channel)", bw: 35,  mem: 12 },
    { id: "gpu",     label: "GTX 1650 4 GB (GDDR6 VRAM)",                            bw: 150, mem: 3.5 },
    { id: "m2",      label: "Mac M2 16 GB (unified memory)",                         bw: 85,  mem: 11 },
    { id: "custom",  label: "Custom machine…",                                      bw: null, mem: null }
  ];
  var QUANTS = [
    { id: "fp32", label: "fp32 — 4 bytes/param (training precision)",       b: 4 },
    { id: "fp16", label: "fp16 / bf16 — 2 bytes/param",                     b: 2 },
    { id: "int8", label: "int8 — 1 byte/param before overhead",              b: 1 },
    { id: "int4", label: "int4 — 0.5 bytes/param before overhead",           b: 0.5 }
  ];
  var SIZES = [
    { p: 0.015, label: "0.015 B — stories15M (this lab's Phase 1 model)" },
    { p: 0.5,   label: "0.5 B" },
    { p: 1,     label: "1 B" },
    { p: 3,     label: "3 B" },
    { p: 7,     label: "7 B — classic laptop-size model" },
    { p: 9,     label: "9 B" },
    { p: 14,    label: "14 B" },
    { p: 26,    label: "26 B — Inkling-2-Mini-class (total params)" },
    { p: 32,    label: "32 B" },
    { p: 70,    label: "70 B" }
  ];

  function fill(sel, items, fn) {
    items.forEach(function (it, i) {
      var o = document.createElement('option');
      o.value = i; o.textContent = fn(it);
      sel.appendChild(o);
    });
  }

  function fmt(n) {
    return n.toLocaleString(undefined, { maximumSignificantDigits: 3 });
  }

  function mount(el) {
    el.innerHTML =
      '<h4>Predict before you download</h4>' +
      '<div class="controls">' +
      '  <label>Machine <select id="trc-machine"></select></label>' +
      '  <label>Model size (total parameters) <select id="trc-size"></select></label>' +
      '  <label>Quantization <select id="trc-quant"></select></label>' +
      '  <label style="display:none">Custom effective bandwidth, GB/s <input type="number" id="trc-bw" min="1" max="3000" step="any" value="35" required></label>' +
      '  <label style="display:none">Custom usable memory, GB <input type="number" id="trc-mem" min="0.5" max="512" step="any" value="11" required></label>' +
      '</div>' +
      '<details style="margin-top:.6rem"><summary>Mixture-of-Experts? (peek ahead)</summary>' +
      '  <p style="margin:.4rem 0;font-size:.85rem;color:var(--ink-soft)">Count the shared layers and the experts used for one token. All experts count toward the memory budget. Leave this field empty for a dense model.</p>' +
      '  <label>Active parameters, B <input type="number" id="trc-active" min="0" step="any" placeholder="e.g. 5.4 for a 26B MoE"></label>' +
      '</details>' +
      '<div id="trc-out" style="margin-top:1rem" aria-live="polite"></div>' +
      '<p class="cite" style="margin-top:.8rem">The estimate assumes one sequence and one read of each active weight per generated token. Quantization scales, higher-precision tensors, the KV cache, and working buffers can increase memory use. Machine presets are illustrative.</p>';

    var machineSel = el.querySelector('#trc-machine');
    var sizeSel = el.querySelector('#trc-size');
    var quantSel = el.querySelector('#trc-quant');
    var bwIn = el.querySelector('#trc-bw');
    var memIn = el.querySelector('#trc-mem');
    var activeIn = el.querySelector('#trc-active');
    var output = el.querySelector('#trc-out');

    fill(machineSel, MACHINES, function (m) { return m.label; });
    fill(sizeSel, SIZES, function (s) { return s.label; });
    fill(quantSel, QUANTS, function (q) { return q.label; });
    sizeSel.value = 7;   // a good default conversation-starter
    quantSel.value = 3;  // int4

    function recompute() {
      var m = MACHINES[+machineSel.value];
      var custom = m.id === "custom";
      el.querySelectorAll('.controls label')[3].style.display = custom ? "block" : "none";
      el.querySelectorAll('.controls label')[4].style.display = custom ? "block" : "none";
      if (custom && (!bwIn.validity.valid || !memIn.validity.valid)) {
        output.textContent = 'Enter a bandwidth between 1 and 3,000 GB/s and usable memory between 0.5 and 512 GB.';
        return;
      }
      var bw = custom ? bwIn.valueAsNumber : m.bw;
      var mem = custom ? memIn.valueAsNumber : m.mem;

      var s = SIZES[+sizeSel.value];
      var q = QUANTS[+quantSel.value];
      activeIn.max = s.p;
      var active = activeIn.value === '' ? s.p : activeIn.valueAsNumber;
      if (!activeIn.validity.valid || active <= 0) {
        output.textContent = 'Under Mixture-of-Experts, enter more than zero and at most ' + fmt(s.p) + ' billion active parameters, or clear the field for a dense model.';
        return;
      }
      var gbWeights = s.p * q.b;
      var gbPerTok = active * q.b;

      var tps = bw / gbPerTok;
      var headroom = mem - gbWeights;
      var fitLine = '<span class="badge fits">weights fit</span> ' + fmt(headroom) + ' GB remains for overhead and runtime memory.';
      if (headroom === 0) {
        fitLine = '<span class="badge nofit">no runtime headroom</span> The weights alone use the entire budget.';
      } else if (headroom < 0) {
        fitLine = '<span class="badge nofit">weights exceed budget</span> The weights alone exceed the budget by ' + fmt(-headroom) + ' GB.';
      }

      output.innerHTML =
        '<p style="margin:.2rem 0">The weights use an estimated <strong>' + fmt(gbWeights) + ' GB</strong> of the ' + fmt(mem) + ' GB budget. ' + fitLine + '</p>' +
        '<p style="margin:.6rem 0 .2rem">If the model fits in memory, the bandwidth estimate is ' +
        fmt(bw) + ' GB/s ÷ ' + fmt(gbPerTok) + ' GB/token ≈ <strong>' + fmt(tps) + ' tokens/sec</strong>.' +
        (active < s.p ? ' This uses ' + fmt(active) + ' B active parameters per token.' : '') +
        (headroom <= 0 ? ' This budget cannot support that in-memory estimate.' : '') + '</p>';
    }

    [machineSel, sizeSel, quantSel, bwIn, memIn, activeIn].forEach(function (inp) {
      inp.addEventListener('input', recompute);
      inp.addEventListener('change', recompute);
    });
    recompute();
  }

  return { mount: mount };
})();
