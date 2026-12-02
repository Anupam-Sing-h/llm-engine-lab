/* Sample one token from four fixed logits. */
window.SamplingLab = (function () {
  "use strict";

  // Candidate order is descending by logit and stays the same at T > 0.
  var tokens = [' mat', ' floor', ' couch', ' roof'];
  var logits = [3, 2, 1, 0];

  function normalize(weights) {
    var total = weights.reduce(function (sum, weight) { return sum + weight; }, 0);
    return weights.map(function (weight) { return weight / total; });
  }

  function sample(temperature, k, p, u) {
    if (temperature === 0) {
      return { full: [1, 0, 0, 0], final: [1, 0, 0, 0], chosen: 0 };
    }

    var full = normalize(logits.map(function (logit) {
      return Math.exp((logit - logits[0]) / temperature);
    }));
    var afterK = normalize(full.slice(0, k));
    var kept = 0;
    var mass = 0;
    while (kept < afterK.length && mass < p) {
      mass += afterK[kept];
      kept++;
    }
    var final = normalize(afterK.slice(0, kept));
    var cumulative = 0;
    var chosen = 0;
    while (chosen < final.length - 1 && u >= cumulative + final[chosen]) {
      cumulative += final[chosen];
      chosen++;
    }
    while (final.length < tokens.length) {
      final.push(0);
    }
    return { full: full, final: final, chosen: chosen };
  }

  function percent(probability) {
    if (probability > 0 && probability < 0.0001) return '<0.01%';
    return (probability * 100).toFixed(2) + '%';
  }

  function mount(el) {
    el.innerHTML =
      '<h3>Sample one next token</h3>' +
      '<div class="bpe-controls">' +
      '<label class="range-label" for="sampling-temperature">Temperature <span></span></label>' +
      '<input type="range" id="sampling-temperature" min="0" max="2" step="0.1" value="1">' +
      '<label class="range-label" for="sampling-k">Top-k <span></span></label>' +
      '<input type="range" id="sampling-k" min="1" max="4" step="1" value="4">' +
      '<label class="range-label" for="sampling-p">Top-p <span></span></label>' +
      '<input type="range" id="sampling-p" min="0.1" max="1" step="0.01" value="0.9">' +
      '<label class="range-label" for="sampling-draw">Draw u <span></span></label>' +
      '<input type="range" id="sampling-draw" min="0" max="0.99" step="0.01" value="0.80">' +
      '</div>' +
      '<div class="table-scroll"><table aria-label="Next-token probabilities">' +
      '<thead><tr><th scope="col">Token</th><th scope="col">Logit</th>' +
      '<th scope="col">Softmax</th><th scope="col">Final</th></tr></thead>' +
      '<tbody></tbody></table></div>' +
      '<p class="roundtrip" id="sampling-result" aria-live="polite"></p>';

    var temperature = el.querySelector('#sampling-temperature');
    var k = el.querySelector('#sampling-k');
    var p = el.querySelector('#sampling-p');
    var draw = el.querySelector('#sampling-draw');
    var body = el.querySelector('tbody');
    var resultOut = el.querySelector('#sampling-result');
    var inputs = [temperature, k, p, draw];
    var decimals = [1, 0, 2, 2];

    function render() {
      var values = inputs.map(function (input, index) {
        var value = Number(input.value);
        input.previousElementSibling.querySelector('span').textContent = value.toFixed(decimals[index]);
        return value;
      });
      var result = sample.apply(null, values);
      body.replaceChildren();
      tokens.forEach(function (token, index) {
        var row = body.insertRow();
        var tokenHeader = document.createElement('th');
        tokenHeader.scope = 'row';
        var code = document.createElement('code');
        code.textContent = JSON.stringify(token);
        tokenHeader.appendChild(code);
        row.appendChild(tokenHeader);
        row.insertCell().textContent = logits[index];
        row.insertCell().textContent = values[0] === 0 ? '—' : percent(result.full[index]);
        row.insertCell().textContent = percent(result.final[index]);
      });
      var emitted = document.createElement('code');
      emitted.textContent = JSON.stringify(tokens[result.chosen]);
      resultOut.replaceChildren('Emitted ', emitted, values[0] === 0
        ? '. At zero temperature, greedy decoding picks the highest logit.'
        : ' for u = ' + values[3].toFixed(2) + '.');
    }

    inputs.forEach(function (input) { input.addEventListener('input', render); });
    render();
  }

  return { mount: mount };
})();
