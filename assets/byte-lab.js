/* byte-lab.js — interactive UTF-8 / code-point / GPT-2 byte-symbol visualizer. */
window.ByteLab = (function () {
  "use strict";
  var esc = window.LabDom.escapeHtml;

  function mount(el) {
    el.innerHTML =
      '<h4>UTF-8 byte lab</h4>' +
      '<p class="widget-sub">Type text. See the Unicode code points, the exact UTF-8 bytes, and the visible symbols a GPT-style byte tokenizer starts from.</p>' +
      '<div class="preset-row">' +
      '  <button type="button" data-preset="A">A</button>' +
      '  <button type="button" data-preset="é">é</button>' +
      '  <button type="button" data-preset="ह">ह</button>' +
      '  <button type="button" data-preset="🙂">🙂</button>' +
      '  <button type="button" data-preset="é">e + combining accent</button>' +
      '</div>' +
      '<label class="field-label" for="byte-input">Text</label>' +
      '<textarea id="byte-input" rows="2" maxlength="2000" spellcheck="false">A é ह 🙂 é</textarea>' +
      '<div class="widget-actions"><button type="button" id="byte-run">Visualize bytes</button></div>' +
      '<div id="byte-metrics" class="metric-row"></div>' +
      '<div id="byte-output"></div>' +
      '<p class="widget-note">Green = ASCII byte · orange = UTF-8 start byte · blue = continuation byte. The model can receive tokens that split <em>inside</em> one character; the decoder buffers bytes until UTF-8 is complete.</p>';

    var input = el.querySelector("#byte-input");
    var output = el.querySelector("#byte-output");
    var metrics = el.querySelector("#byte-metrics");

    function render() {
      var text = input.value;
      var info = window.BpeCore.utf8Info(text);
      var byteCount = info.reduce(function (n, row) { return n + row.bytes.length; }, 0);
      metrics.innerHTML =
        metric(text.length, "JS code units") +
        metric(info.length, "Unicode code points") +
        metric(byteCount, "UTF-8 bytes");

      if (!info.length) {
        output.innerHTML = '<p class="empty">Type something above.</p>';
        return;
      }
      var rows = info.map(function (row) {
        var byteChips = row.bytes.map(function (b, i) {
          var role = window.BpeCore.utf8Role(row.bytes, i);
          return '<span class="byte-chip ' + role + '" title="' + row.binary[i] + '">' +
                 b.toString(16).padStart(2, "0").toUpperCase() + '</span>';
        }).join("");
        var symbols = row.symbols.map(function (s) {
          return '<span class="symbol-chip">' + esc(s) + '</span>';
        }).join("");
        return '<tr>' +
          '<td class="glyph-cell">' + esc(row.char) + '</td>' +
          '<td><code>' + row.codePoint + '</code></td>' +
          '<td><div class="byte-chip-row">' + byteChips + '</div></td>' +
          '<td><div class="symbol-chip-row">' + symbols + '</div></td>' +
          '</tr>';
      }).join("");
      output.innerHTML =
        '<div class="table-scroll"><table class="byte-table"><thead><tr>' +
        '<th>Character</th><th>Code point</th><th>UTF-8 bytes (hex)</th><th>GPT-2 symbols</th>' +
        '</tr></thead><tbody>' + rows + '</tbody></table></div>';
    }

    function metric(value, label) {
      return '<div class="metric"><strong>' + value + '</strong><span>' + esc(label) + '</span></div>';
    }

    el.querySelector("#byte-run").addEventListener("click", render);
    el.querySelectorAll("[data-preset]").forEach(function (btn) {
      btn.addEventListener("click", function () { input.value = btn.dataset.preset; render(); });
    });
    input.addEventListener("input", render);
    render();
  }

  return { mount: mount };
})();
