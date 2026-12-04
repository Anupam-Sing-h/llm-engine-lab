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

    var adjusted = logits.map(function (logit) {
      return (logit - logits[0]) / temperature;
    });
    var full = normalize(adjusted.map(Math.exp));
    var afterK = normalize(full.slice(0, k));
    var coverage = [];
    var mass = 0;
    while (coverage.length < afterK.length && mass < p) {
      mass += afterK[coverage.length];
      coverage.push(mass);
    }
    var final = normalize(afterK.slice(0, coverage.length));
    var cumulative = 0;
    var chosen = 0;
    while (chosen < final.length - 1 && u >= cumulative + final[chosen]) {
      cumulative += final[chosen];
      chosen++;
    }
    var intervalEnd = chosen === final.length - 1 ? 1 : cumulative + final[chosen];
    while (final.length < tokens.length) {
      final.push(0);
    }
    return {
      full: full, final: final, chosen: chosen,
      trace: { adjusted: adjusted, afterK: afterK, coverage: coverage,
        intervalStart: cumulative, intervalEnd: intervalEnd }
    };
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
      '<details id="sampling-trace" open><summary>Trace the calculation</summary>' +
      '<p>The lists follow the token order in the table. Values may be rounded.</p>' +
      '<ol>' +
      '<li><strong>Temperature.</strong> Subtract the largest logit and divide by temperature. ' +
      'The adjusted logits are <code id="sampling-adjusted"></code>. Exponentiate and normalize to get the Softmax column.</li>' +
      '<li><strong>Top-k.</strong> <span id="sampling-after-k"></span></li>' +
      '<li><strong>Top-p.</strong> <span id="sampling-coverage"></span></li>' +
      '<li><strong>Renormalize.</strong> Divide the kept shares by their total of ' +
      '<span id="sampling-mass"></span> to get the Final column.</li>' +
      '<li><strong>Sample.</strong> <span id="sampling-interval"></span> The lower bound is included.</li>' +
      '</ol></details>' +
      '<p class="roundtrip" id="sampling-result" aria-live="polite"></p>';

    var temperature = el.querySelector('#sampling-temperature');
    var k = el.querySelector('#sampling-k');
    var p = el.querySelector('#sampling-p');
    var draw = el.querySelector('#sampling-draw');
    var body = el.querySelector('tbody');
    var trace = el.querySelector('#sampling-trace');
    var adjustedOut = el.querySelector('#sampling-adjusted');
    var afterKOut = el.querySelector('#sampling-after-k');
    var coverageOut = el.querySelector('#sampling-coverage');
    var massOut = el.querySelector('#sampling-mass');
    var intervalOut = el.querySelector('#sampling-interval');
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
      var steps = result.trace;
      trace.hidden = !steps;
      if (steps) {
        var keptAfterK = steps.afterK.length;
        var keptAfterP = steps.coverage.length;
        adjustedOut.textContent = '[' + steps.adjusted.map(function (logit) {
          return Number(logit.toFixed(2));
        }).join(', ') + ']';
        afterKOut.textContent = 'Keep the first ' + keptAfterK + (keptAfterK === 1 ? ' candidate' : ' candidates') +
          ' and normalize their Softmax shares. ' +
          'Their shares are [' + steps.afterK.map(percent).join(', ') + '].';
        var cutoff = percent(values[2]);
        var coverage = steps.coverage.map(function (mass, index) {
          var share = percent(mass);
          return index < steps.coverage.length - 1 && share === cutoff ? '<' + share : share;
        });
        coverageOut.textContent = 'Add shares until the total reaches p = ' + values[2].toFixed(2) + '. ' +
          'The running totals are [' + coverage.join(', ') + ']. Keep the first ' +
          keptAfterP + (keptAfterP === 1 ? ' candidate.' : ' candidates.');
        massOut.textContent = percent(steps.coverage[keptAfterP - 1]);
        var upperBound = steps.intervalEnd.toFixed(4);
        if (Number(upperBound) <= values[3]) upperBound = String(steps.intervalEnd);
        intervalOut.textContent = 'The draw ' + values[3].toFixed(2) + ' falls in [' +
          steps.intervalStart.toFixed(4) + ', ' + upperBound + ').';
      }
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
