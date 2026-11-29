/* tok-rate-calculator.js — the Lesson 0001 prediction machine.
   Implements the one rule of thumb:
     tokens/sec ≈ effective bandwidth (GB/s) ÷ bytes of weights per token
   Convenient units: params in billions × bytes/param = GB touched per token.
   Machine presets use EFFECTIVE bandwidth (~60–75% of peak) for the user's
   actual hardware. Rule of thumb only: ignores KV cache, activation traffic,
   kernel efficiency — later lessons refine it. */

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
    { id: "int8", label: "int8 — 1 byte/param (Q8_0-class)",                b: 1 },
    { id: "int4", label: "int4 — 0.5 bytes/param (Q4_K-class)",             b: 0.5 }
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
    return n.toLocaleString(undefined, { maximumFractionDigits: n < 100 ? 1 : 0 });
  }

  function verdict(t) {
    if (t >= 200) return "basically instant";
    if (t >= 60)  return "snappy";
    if (t >= 20)  return "a comfortable reading pace";
    if (t >= 8)   return "usable, a little labored";
    if (t >= 3)   return "patience required";
    return "painful";
  }

  function mount(el) {
    el.innerHTML =
      '<h4>Predict before you download</h4>' +
      '<div class="controls">' +
      '  <label>Machine <select id="trc-machine"></select></label>' +
      '  <label>Model size (total parameters) <select id="trc-size"></select></label>' +
      '  <label>Quantization <select id="trc-quant"></select></label>' +
      '  <label style="display:none">Custom effective bandwidth, GB/s <input type="number" id="trc-bw" min="1" max="3000" step="1" value="35"></label>' +
      '  <label style="display:none">Custom usable memory, GB <input type="number" id="trc-mem" min="0.5" max="512" step="0.5" value="11"></label>' +
      '</div>' +
      '<details style="margin-top:.6rem"><summary>Mixture-of-Experts? (peek ahead)</summary>' +
      '  <p style="margin:.4rem 0;font-size:.85rem;color:var(--ink-soft)">MoE models multiply only their <em>active</em> experts per token, but store <em>all</em> parameters in memory. So: memory follows total, speed follows active.</p>' +
      '  <label>Active parameters, B <input type="number" id="trc-active" min="0.1" step="0.1" placeholder="e.g. 5.4 for a 26B MoE"></label>' +
      '</details>' +
      '<div id="trc-out" style="margin-top:1rem"></div>' +
      '<p class="cite" style="margin-top:.8rem">Rule of thumb: ignores the KV cache, activation traffic, and kernel efficiency (presets already assume <em>effective</em> bandwidth — roughly 60–75% of the peak number on a spec sheet). Later lessons add the missing pieces.</p>';

    var machineSel = el.querySelector('#trc-machine');
    var sizeSel = el.querySelector('#trc-size');
    var quantSel = el.querySelector('#trc-quant');
    var bwIn = el.querySelector('#trc-bw');
    var memIn = el.querySelector('#trc-mem');
    var activeIn = el.querySelector('#trc-active');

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
      var bw = custom ? (+bwIn.value || 35) : m.bw;
      var mem = custom ? (+memIn.value || 11) : m.mem;

      var s = SIZES[+sizeSel.value];
      var q = QUANTS[+quantSel.value];
      var gbWeights = s.p * q.b;          // what memory must hold
      var active = s.p;
      var moeDetails = el.querySelector('details');
      var activeVal = parseFloat(activeIn.value);
      if (activeVal > 0) active = activeVal;   // MoE: speed follows active params
      var gbPerTok = active * q.b;             // what each token actually touches

      var tps = bw / gbPerTok;
      var fits = gbWeights <= mem;
      var headroom = mem - gbWeights;

      var badge = fits
        ? '<span class="badge fits">fits</span>'
        : '<span class="badge nofit">does not fit</span>';
      var fitLine = fits
        ? ' leaving ~' + fmt(headroom) + ' GB for the KV cache and apps'
        : ' — this is where offloading or a smaller quant enters the story (Phase 5)';

      el.querySelector('#trc-out').innerHTML =
        '<p style="margin:.2rem 0">Weights: <strong>' + fmt(gbWeights) + ' GB</strong> on disk and in memory — ' +
        'needs ' + fmt(mem) + ' GB usable: ' + badge + fitLine + '.</p>' +
        '<p style="margin:.6rem 0 .2rem">Predicted generation: <strong>' + fmt(tps) + ' tokens/sec</strong>' +
        ' ≈ ' + fmt(tps * 0.75) + ' words/sec' +
        (active < s.p ? ' (speed from ' + active + ' B active; memory from ' + s.p + ' B total)' : '') +
        ' — ' + verdict(tps) + '.</p>';
    }

    [machineSel, sizeSel, quantSel, bwIn, memIn, activeIn].forEach(function (inp) {
      inp.addEventListener('input', recompute);
      inp.addEventListener('change', recompute);
    });
    moeDetailsHook(el, recompute);
    recompute();
  }

  /* opening/closing a <details> doesn't fire input events — hook it */
  function moeDetailsHook(el, recompute) {
    el.querySelector('details').addEventListener('toggle', recompute);
  }

  return { mount: mount };
})();
