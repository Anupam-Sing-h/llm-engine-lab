/* tokenizer-forensics.js — predict-then-reveal tokenizer pathology cards. */
window.TokenizerForensics = (function () {
  "use strict";
  var esc = window.LabDom.escapeHtml;

  var CASES = [
    {
      title: "The invisible leading space",
      text: "the  vs.  the",
      segments: ["the", "Ġthe"],
      bytes: "3 bytes vs 4 bytes",
      why: "GPT-style tokenizers often learn a token for space+word. SentencePiece writes the same idea as ▁. A trailing or leading space can therefore change the token sequence without looking different."
    },
    {
      title: "A long English word",
      text: "antidisestablishmentarianism",
      segments: ["anti", "dis", "establish", "ment", "arian", "ism"],
      bytes: "28 ASCII bytes",
      why: "Tokens are learned subword chunks, not dictionary words. Rare long words fall back to several smaller pieces; common pieces survive."
    },
    {
      title: "Arithmetic is not one number",
      text: "1234567890",
      segments: ["123", "456", "789", "0"],
      bytes: "10 ASCII bytes",
      why: "Digit strings are often split into short groups. The model sees token IDs, not the integer 1234567890, which is one reason exact long arithmetic is fragile."
    },
    {
      title: "Hindi takes more bytes",
      text: "नमस्ते",
      segments: ["न", "म", "स", "्", "त", "े"],
      bytes: "6 code points · 18 UTF-8 bytes",
      why: "This is one possible character-level segmentation, not a claim about a specific production tokenizer. A tokenizer trained mostly on English may spend several tokens on each non-English character."
    },
    {
      title: "An emoji can be one token — or four",
      text: "🙂",
      segments: ["[F0]", "[9F]", "[99]", "[82]"],
      bytes: "1 code point · 4 UTF-8 bytes",
      why: "Byte-level BPE always has a fallback: at worst, four base-byte tokens. If the training corpus contained this emoji often, a merge can make it one token."
    },
    {
      title: "Code indentation is data",
      text: "    return value;",
      segments: ["ĠĠĠĠ", "return", "Ġvalue", ";"],
      bytes: "spaces are real bytes",
      why: "Whitespace is not discarded. Indentation, tabs, and newlines become tokens (Ġ, Ċ, and similar visible symbols), which is why code tokenizers are trained on code-heavy corpora."
    },
    {
      title: "One visible character can be two code points",
      text: "é",
      segments: ["e", "◌́"],
      bytes: "2 code points · 3 UTF-8 bytes",
      why: "The accent is a combining mark, not a separate precomposed character. Visually identical strings can have different code-point and byte sequences — Unicode normalization exists for this."
    },
    {
      title: "Repetition has its own tokens",
      text: "aaaaaaaaaa",
      segments: ["aa", "aa", "aa", "aa", "a"],
      bytes: "10 ASCII bytes",
      why: "A tokenizer trained on repetition-heavy data may learn double- or triple-letter pieces. That can help spelling — but it does not mean the model counts characters reliably."
    }
  ];

  function mount(el) {
    el.innerHTML =
      '<h4>Tokenizer forensics: predict, then reveal</h4>' +
      '<p class="widget-sub">These are <strong>illustrative</strong> segmentations, not output from one fixed production tokenizer. The skill you’re practicing is explaining <em>why</em> a split is plausible.</p>' +
      CASES.map(function (c, i) {
        return '<section class="case-card">' +
          '<h5>' + (i + 1) + '. ' + esc(c.title) + '</h5>' +
          '<div class="case-text">' + esc(c.text) + '</div>' +
          '<label class="field-label" for="case-prediction-' + i + '">Your prediction: where will it split, and why?</label>' +
          '<input id="case-prediction-' + i + '" type="text" maxlength="300" class="case-prediction" placeholder="Write a guess before revealing…">' +
          '<button type="button" class="reveal-btn" data-case="' + i + '" aria-expanded="false" aria-controls="case-answer-' + i + '">Reveal one plausible split</button>' +
          '<div class="case-answer" id="case-answer-' + i + '" role="region" aria-label="Explanation for case ' + (i + 1) + '" hidden>' +
            '<div class="case-segments">' + c.segments.map(function (s) { return '<span>' + esc(s) + '</span>'; }).join("") + '</div>' +
            '<p class="case-bytes">' + esc(c.bytes) + '</p>' +
            '<p>' + esc(c.why) + '</p>' +
          '</div>' +
          '</section>';
      }).join("");

    el.querySelectorAll(".reveal-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var answer = el.querySelector("#case-answer-" + btn.dataset.case);
        answer.hidden = !answer.hidden;
        btn.setAttribute("aria-expanded", String(!answer.hidden));
        btn.textContent = answer.hidden ? "Reveal one plausible split" : "Hide explanation";
      });
    });
  }

  return { mount: mount };
})();
