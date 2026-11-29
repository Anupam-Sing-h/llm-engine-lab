/* loop-stepper.js — stepped walkthrough of the generation loop.
   Reusable component (Lesson 0001 uses it for the basic loop; later lessons
   reuse it for sampling and KV-cache variations).
   Usage:
     LabLoop.mount(el, {
       stations: [
         { name: "Encode",  hint: "text → ids" },
         { name: "Forward", hint: "ids → scores" },
         ...
       ],
       outputPrefix: "One day, a little dragon found a",
       honesty: "line of fine print shown under the widget",
       steps: [
         { active: 0, text: "…", emit: null },
         { active: 3, text: "…", emit: " magic" },
       ]
     });
   Steps with `emit` append text to the output panel as if generated.
*/
window.LabLoop = (function () {
  function mount(el, cfg) {
    var stationsHtml = cfg.stations.map(function (st) {
      return '<div class="station" data-st="' + st.name + '">' +
             '<span class="n">' + st.name + '</span>' +
             '<p>' + st.hint + '</p></div>';
    }).join('');
    var arrows = '<div class="arrowline">↓ &nbsp;·&nbsp; the loop repeats ↺ &nbsp;·&nbsp; ↓</div>';

    el.innerHTML =
      '<h4>' + (cfg.title || "The generation loop, one step at a time") + '</h4>' +
      '<div class="stations">' + stationsHtml + arrows + '</div>' +
      '<div class="controls" style="margin:.4rem 0">' +
      '  <button type="button" id="loop-step">Step</button>' +
      '  <button type="button" class="ghost" id="loop-reset">Reset</button>' +
      '</div>' +
      '<div class="loop-note" id="loop-note">' + cfg.intro + '</div>' +
      '<div class="loop-out" id="loop-out"></div>' +
      '<p class="loop-meta" id="loop-meta"></p>';

    var state = { i: 0, emitted: [] };
    var note = el.querySelector('#loop-note');
    var out = el.querySelector('#loop-out');
    var meta = el.querySelector('#loop-meta');
    var stepBtn = el.querySelector('#loop-step');
    var stationEls = el.querySelectorAll('.station');

    function render() {
      out.innerHTML = cfg.outputPrefix +
        '<span class="generated">' + state.emitted.join('') + '</span>' +
        '<span class="generated" style="opacity:.45">▌</span>';
    }
    function reset() {
      state = { i: 0, emitted: [] };
      stationEls.forEach(function (s) { s.classList.remove('active'); });
      note.innerHTML = cfg.intro;
      meta.textContent = 'Ready — each press of Step advances one stage.';
      stepBtn.disabled = false;
      stepBtn.textContent = 'Step';
      render();
    }

    stepBtn.addEventListener('click', function () {
      if (state.i >= cfg.steps.length) { reset(); return; }
      var step = cfg.steps[state.i];
      stationEls.forEach(function (s) { s.classList.remove('active'); });
      if (step.active >= 0) stationEls[step.active].classList.add('active');
      note.innerHTML = step.text;
      if (step.emit) state.emitted.push(step.emit);
      render();
      state.i++;
      meta.textContent = (step.emit ? 'Token ' + state.emitted.length + ' generated. ' : '') +
        (state.i >= cfg.steps.length
          ? 'End of the scripted demo — Reset to replay. (The real loop just continues…)'
          : 'Stage ' + state.i + ' of ' + cfg.steps.length + '.');
      if (state.i >= cfg.steps.length) {
        stepBtn.textContent = 'Reset';
      }
    });

    el.querySelector('#loop-reset').addEventListener('click', reset);
    if (cfg.honesty) {
      var p = document.createElement('p');
      p.className = 'cite';
      p.style.marginTop = '.6rem';
      p.textContent = cfg.honesty;
      el.appendChild(p);
    }
    reset();
  }

  return { mount: mount };
})();
