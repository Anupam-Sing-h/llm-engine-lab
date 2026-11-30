/* bpe-playground.js — interactive, traced toy byte-level BPE encoder. */
window.BpePlayground = (function () {
  "use strict";
  var esc = window.LabDom.escapeHtml;

  function visible(text) {
    return esc(text.replace(/ /g, "␠").replace(/\n/g, "↵").replace(/\t/g, "⇥"));
  }

  function chips(symbols, freshIndex) {
    return symbols.map(function (s, i) {
      return '<span class="bpe-symbol ' + (i === freshIndex ? "fresh" : "") + '">' + esc(s) + '</span>';
    }).join("");
  }

  function mount(el) {
    el.innerHTML =
      '<h4>BPE merge playground</h4>' +
      '<p class="widget-sub">A hand-authored merge table, real BPE encoding logic. Change the number of merge rules and watch token count move.</p>' +
      '<label class="field-label" for="bpe-input">Text</label>' +
      '<input id="bpe-input" type="text" maxlength="300" value="lower lowest newest widest" spellcheck="false">' +
      '<div class="bpe-controls">' +
      '  <label class="check-label"><input id="bpe-pre" type="checkbox" checked> Pre-tokenize first</label>' +
      '  <label class="range-label" for="bpe-limit">Use first <strong id="bpe-limit-label">' + window.BpeCore.TOY_MERGES.length + '</strong> merge rules</label>' +
      '  <input id="bpe-limit" type="range" min="0" max="' + window.BpeCore.TOY_MERGES.length + '" value="' + window.BpeCore.TOY_MERGES.length + '">' +
      '</div>' +
      '<div class="widget-actions"><button type="button" id="bpe-run">Encode + trace</button></div>' +
      '<div id="bpe-metrics" class="metric-row"></div>' +
      '<div id="bpe-output"></div>' +
      '<p class="widget-note">Toy IDs: bytes 0–255, then merged symbols 256+. Production vocabularies assign IDs differently. This table is authored to teach the algorithm; the Python lab below <em>trains</em> a table from a corpus.</p>';

    var input = el.querySelector("#bpe-input");
    var pre = el.querySelector("#bpe-pre");
    var limit = el.querySelector("#bpe-limit");
    var limitLabel = el.querySelector("#bpe-limit-label");
    var output = el.querySelector("#bpe-output");
    var metrics = el.querySelector("#bpe-metrics");

    function metric(value, label) {
      return '<div class="metric"><strong>' + value + '</strong><span>' + esc(label) + '</span></div>';
    }

    function render() {
      limitLabel.textContent = limit.value;
      var result = window.BpeCore.encodeToy(input.value, window.BpeCore.TOY_MERGES, {
        pretokenize: pre.checked,
        mergeLimit: Number(limit.value)
      });
      metrics.innerHTML =
        metric(result.pieces.length, "pre-token pieces") +
        metric(result.tokenCount, "final tokens") +
        metric(result.byteCount, "UTF-8 bytes") +
        metric(result.tokenCount ? (result.byteCount / result.tokenCount).toFixed(2) : "0.00", "bytes / token");

      if (!result.pieces.length) {
        output.innerHTML = '<p class="empty">Type something above.</p>';
        return;
      }

      var html = result.pieces.map(function (piece, pieceIndex) {
        var trace = piece.trace.length
          ? '<details class="trace-details" open><summary>Merge trace (' + piece.trace.length + ' steps)</summary>' +
            piece.trace.map(function (step) {
              return '<div class="merge-step">' +
                '<span class="merge-rank">rank ' + step.rank + '</span>' +
                '<span class="merge-pair">' + esc(step.pair[0]) + ' + ' + esc(step.pair[1]) + '</span>' +
                '<span class="merge-count">×' + step.count + '</span>' +
                '<div class="bpe-line">' + chips(step.after, step.after.indexOf(step.pair[0] + step.pair[1])) + '</div>' +
                '</div>';
            }).join("") + '</details>'
          : '<p class="widget-note">No merge rule applies to this piece.</p>';

        var tokens = piece.tokens.map(function (token) {
          var hex = token.bytes.map(function (b) { return b.toString(16).padStart(2, "0"); }).join(" ");
          return '<span class="final-token" title="bytes: ' + esc(hex) + '">' +
                 '<strong>' + esc(token.symbol) + '</strong><small>id ' + token.id + '</small></span>';
        }).join("");

        return '<section class="bpe-piece">' +
          '<h5>Piece ' + (pieceIndex + 1) + ': “' + visible(piece.piece) + '”</h5>' +
          '<div class="bpe-line"><span class="line-label">start</span>' + chips(piece.initial) + '</div>' +
          trace +
          '<div class="bpe-line"><span class="line-label">final</span>' + tokens + '</div>' +
          '</section>';
      }).join("");

      output.innerHTML = html +
        '<div class="roundtrip"><strong>Decoded:</strong> “' + esc(result.text) + '”</div>';
    }

    el.querySelector("#bpe-run").addEventListener("click", render);
    input.addEventListener("input", render);
    pre.addEventListener("change", render);
    limit.addEventListener("input", render);
    render();
  }

  return { mount: mount };
})();
