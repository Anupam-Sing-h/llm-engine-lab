(function () {
  const budget = document.querySelector('#fit-budget');
  const result = document.querySelector('#fit-result');
  const estimates = result.querySelectorAll('[data-fit-estimate]');
  const format = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 });
  const allowanceMiB = 512;
  const capacityMiB = 4096;
  const capacity = format.format(capacityMiB);

  budget.addEventListener('input', function () {
    result.hidden = true;
  });
  budget.addEventListener('submit', function (event) {
    event.preventDefault();
    let bufferTotal = 0;
    for (const cell of estimates) {
      const value = budget.elements.namedItem(cell.dataset.fitEstimate).valueAsNumber;
      cell.textContent = format.format(value);
      bufferTotal += value;
    }
    const planningTotal = bufferTotal + allowanceMiB;
    const verdict = planningTotal <= capacityMiB ? 'fits within' : 'exceeds';
    const roundedTotal = format.format(planningTotal);
    const displayTotal = roundedTotal === capacity
      ? planningTotal.toLocaleString('en-US', { maximumSignificantDigits: 17 })
      : roundedTotal;
    const finiteTotal = Number.isFinite(planningTotal);
    result.querySelector('#fit-buffer-total').textContent = finiteTotal
      ? format.format(bufferTotal)
      : `Above ${capacity}`;
    result.querySelector('#fit-planning-total').textContent =
      finiteTotal
        ? `With the ${allowanceMiB} MiB allowance, your ${displayTotal} MiB budget ${verdict} the card’s ${capacity} MiB capacity.`
        : `Your estimates exceed the card’s ${capacity} MiB capacity before the ${allowanceMiB} MiB allowance.`;
    result.hidden = false;
    result.querySelector('#fit-result-heading').focus();
  });
  budget.hidden = false;
})();
