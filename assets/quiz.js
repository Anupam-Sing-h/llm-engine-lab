/* quiz.js — reusable quiz component for llm-engine-lab lessons.
   Usage from a lesson:
     <div class="quiz" id="quiz"></div>
     LabQuiz.mount(document.getElementById('quiz'), [
       { q: "…?", options: ["…","…","…","…"], correct: 0, why: "…" },
     ]);
   Design rules (per the teach skill):
   - all options for a question are authored equal-length by the lesson author,
     so formatting gives no clue;
   - feedback is immediate: click an option → right/wrong + explanation;
   - a reset button enables retry, which is the point (retrieval practice).
   Note: one quiz per page — score element ids are not namespaced.
*/
window.LabQuiz = (function () {
  var score = { answered: 0, correct: 0 };

  function updateScore(el, total) {
    var s = el.querySelector('#quiz-score');
    s.textContent = score.answered + ' / ' + total + ' answered · ' + score.correct + ' correct';
    if (score.answered === total) {
      s.textContent += score.correct === total
        ? ' — flawless. This one is yours.'
        : ' — retry the misses tomorrow, before the next lesson.';
    }
  }

  function mount(el, questions) {
    var html = ['<p class="score" id="quiz-score" aria-live="polite">0 / ' + questions.length + ' answered · 0 correct</p>'];
    questions.forEach(function (item, qi) {
      var opts = item.options.map(function (o, oi) {
        return '<button type="button" class="opt" data-q="' + qi + '" data-o="' + oi + '">' + o + '</button>';
      }).join('');
      html.push(
        '<div class="q" id="q' + qi + '">' +
        '<p class="qq">' + (qi + 1) + '. ' + item.q + '</p>' +
        opts +
        '<p class="why" id="why' + qi + '"></p>' +
        '</div>'
      );
    });
    html.push('<button type="button" class="ghost" id="quiz-reset">Reset quiz</button>');
    el.innerHTML = html.join('');

    el.addEventListener('click', function (ev) {
      var btn = ev.target.closest('button.opt');
      if (btn) {
        var qi = +btn.dataset.q, oi = +btn.dataset.o;
        var qel = el.querySelector('#q' + qi);
        if (qel.dataset.done) return;
        qel.dataset.done = '1';

        var item = questions[qi];
        var why = el.querySelector('#why' + qi);
        score.answered++;
        if (oi === item.correct) {
          score.correct++;
          btn.classList.add('correct');
          why.innerHTML = '<span class="verdict-good">Correct.</span> ' + item.why;
        } else {
          btn.classList.add('wrong');
          el.querySelector('.opt[data-q="' + qi + '"][data-o="' + item.correct + '"]').classList.add('correct');
          why.innerHTML = '<span class="verdict-bad">Not quite.</span> ' + item.why;
        }
        why.classList.add('show');
        qel.querySelectorAll('button.opt').forEach(function (b) { b.disabled = true; });
        updateScore(el, questions.length);
        return;
      }
      if (ev.target.id === 'quiz-reset') {
        el.querySelectorAll('button.opt').forEach(function (b) {
          b.disabled = false; b.classList.remove('correct', 'wrong');
        });
        el.querySelectorAll('.why').forEach(function (w) { w.classList.remove('show'); w.innerHTML = ''; });
        el.querySelectorAll('.q').forEach(function (q) { q.removeAttribute('data-done'); });
        score.answered = 0; score.correct = 0;
        updateScore(el, questions.length);
      }
    });
  }

  return { mount: mount };
})();
