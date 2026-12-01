/* Compare token IDs from the lesson's BPE encoder to find reusable KV blocks. */
window.PrefixLab = (function () {
  "use strict";

  function mount(el) {
    var firstPrompt = "lower lowest newest widest";
    function tokenize(text) {
      var result = window.BpeCore.encodeToy(text, window.BpeCore.TOY_MERGES);
      return result.pieces.flatMap(function (piece) { return piece.tokens; });
    }
    var cached = tokenize(firstPrompt);
    el.innerHTML =
      '<h4>Reuse a previous prompt</h4>' +
      '<p>Suppose the engine kept the attention keys and values for <code>' + firstPrompt + '</code>. ' +
      'Both requests use the same model and tokenizer. How much of the second prompt can use those cached values?</p>' +
      '<p>First prompt IDs: <code>' + cached.map(function (token) { return token.id; }).join(' · ') + '</code></p>' +
      '<label class="field-label" for="prefix-prompt">Second prompt</label>' +
      '<input type="text" id="prefix-prompt" value="lower lowest newest lower" maxlength="120" spellcheck="false">' +
      '<div class="controls"><label>Tokens per cache block <select id="prefix-block">' +
      '<option>1</option><option selected>2</option><option>4</option></select></label></div>' +
      '<p class="bpe-line" id="prefix-ids" aria-label="Second prompt tokens"></p>' +
      '<p class="roundtrip" id="prefix-result" aria-live="polite"></p>' +
      '<details><summary>Why does changing the first word matter?</summary>' +
      '<p>Change the first word to <code>newest</code> and leave the rest alone. Each later position attends to a different prefix, so the stored keys and values for that suffix cannot be reused as a block. ' +
      'Restore the first word and switch to one token per block. All three matching positions now form complete blocks.</p></details>' +
      '<p class="widget-note">This exercise counts complete matching KV blocks in an ideal cache. A cache hit can save prompt processing. The model still has to generate the reply. ' +
      '<a href="https://docs.vllm.ai/en/latest/design/prefix_caching/">How vLLM identifies a reusable block</a>.</p>';

    var prompt = el.querySelector('#prefix-prompt');
    var blockSize = el.querySelector('#prefix-block');
    var tokensOut = el.querySelector('#prefix-ids');
    var resultOut = el.querySelector('#prefix-result');
    function render() {
      var tokens = tokenize(prompt.value);
      var shared = 0;
      while (shared < cached.length && shared < tokens.length && cached[shared].id === tokens[shared].id) {
        shared++;
      }
      var size = Number(blockSize.value);
      var blocks = Math.floor(shared / size);
      tokensOut.replaceChildren();
      tokens.forEach(function (token, i) {
        var chip = document.createElement('span');
        chip.className = 'final-token';
        var symbol = document.createElement('strong');
        symbol.textContent = token.symbol;
        var label = document.createElement('small');
        label.textContent = token.id + (i < blocks * size ? ' · reusable' : ' · uncached');
        chip.append(symbol, label);
        tokensOut.appendChild(chip);
      });
      resultOut.textContent = tokens.length
        ? 'Matching prefix: ' + shared + ' of ' + tokens.length + ' tokens. Complete blocks: ' +
          blocks + '. Reusable positions: ' + (blocks * size) + '.'
        : 'Enter a second prompt to compare its token IDs.';
    }
    prompt.addEventListener('input', render);
    blockSize.addEventListener('change', render);
    render();
  }

  return { mount: mount };
})();
