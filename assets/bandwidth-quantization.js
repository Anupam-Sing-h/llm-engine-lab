(function () {
  const budget = document.querySelector('#decode-budget');
  const bandwidth = document.querySelector('#read-bandwidth');
  const context = document.querySelector('#visible-context');
  const budgetResult = document.querySelector('#budget-result');
  const denseBytes = 60751872;
  const kvBytesPerPosition = 6 * 2 * 288 * 4;
  const format = new Intl.NumberFormat('en-US');

  function updateBudget() {
    if (!bandwidth.validity.valid || !Number.isFinite(bandwidth.valueAsNumber)) {
      budgetResult.textContent = 'Enter a bandwidth between 0.01 and 1000 GB/s.';
      return;
    }
    const kvBytes = kvBytesPerPosition * Number(context.value);
    const total = denseBytes + kvBytes;
    const rate = bandwidth.valueAsNumber * 1e9 / total;
    budgetResult.textContent = `KV read ${format.format(kvBytes)} bytes. Total ${format.format(total)} bytes per token. Estimate ${rate.toFixed(2)} tokens/s.`;
  }

  const outlier = document.querySelector('#weight-outlier');
  const vectorRows = document.querySelector('#vector-rows');
  const vectorErrors = document.querySelector('#vector-errors');

  function updateVector() {
    const weights = [-1, -0.5, 0.1, 0.5, outlier.checked ? 8 : 1];
    const peak = Math.max(...weights.map(Math.abs));
    const scale = peak / 127;
    const errors = [];
    const rows = weights.map(weight => {
      const code = Math.sign(weight) * Math.round(Math.abs(weight) / peak * 127);
      const restored = code * scale;
      errors.push(Math.abs(weight - restored));
      const row = document.createElement('tr');
      for (const value of [weight, code, restored.toFixed(6)]) {
        const cell = document.createElement('td');
        cell.textContent = value;
        row.append(cell);
      }
      return row;
    });
    vectorRows.replaceChildren(...rows);
    const rmse = Math.hypot(...errors) / Math.sqrt(errors.length);
    vectorErrors.textContent = `Scale ${scale.toFixed(9)}. Maximum absolute error ${Math.max(...errors).toFixed(9)}. RMSE ${rmse.toFixed(9)}.`;
  }

  bandwidth.addEventListener('input', updateBudget);
  context.addEventListener('change', updateBudget);
  outlier.addEventListener('change', updateVector);
  updateBudget();
  updateVector();
  budget.hidden = false;
  document.querySelector('#one-vector').hidden = false;

  LabQuiz.mount(document.querySelector('#bandwidth-quiz'), [
    {
      q: 'Which payload grows with the visible context in this estimate?',
      options: ['The cached keys and values', 'The feed-forward projection matrices', 'The tied vocabulary classifier', 'The size of each weight'],
      correct: 0,
      why: 'Attention reads earlier keys and values. The same dense matrices are used at every position.'
    },
    {
      q: 'What happens to the scale when the largest weight magnitude increases?',
      options: ['The scale becomes smaller', 'The scale becomes larger', 'The scale becomes zero', 'The scale stays fixed'],
      correct: 1,
      why: 'The scale is the maximum magnitude divided by 127. A larger scale spaces the reconstructed values farther apart.'
    }
  ]);
})();
