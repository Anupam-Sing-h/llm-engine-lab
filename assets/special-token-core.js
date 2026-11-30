/* special-token-core.js — pure control-token logic for the course.
   UMD: browser window.SpecialTokenCore or Node require().
   Security invariant: trusted template markers are inserted as tokens directly;
   untrusted message content is always scanned with special-token parsing OFF. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.SpecialTokenCore = factory();
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var SPECIALS = [
    { text: "<|system|>", id: 1001 },
    { text: "<|user|>", id: 1002 },
    { text: "<|assistant|>", id: 1003 },
    { text: "<|end|>", id: 1004 }
  ];

  function ordinaryPieces(text) {
    return text.match(/\s+|[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]/g) || [];
  }

  function special(text) {
    for (var i = 0; i < SPECIALS.length; i++) {
      if (SPECIALS[i].text === text) return { text: text, id: SPECIALS[i].id, special: true };
    }
    throw new Error("unknown special token: " + text);
  }

  function scan(text, parseSpecials, ordinaryIds) {
    ordinaryIds = ordinaryIds || new Map();
    var tokens = [];
    var i = 0;
    while (i < text.length) {
      var match = null;
      if (parseSpecials) {
        for (var s = 0; s < SPECIALS.length; s++) {
          if (text.startsWith(SPECIALS[s].text, i)) { match = SPECIALS[s]; break; }
        }
      }
      if (match) {
        tokens.push({ text: match.text, id: match.id, special: true });
        i += match.text.length;
        continue;
      }

      var next = text.length;
      if (parseSpecials) {
        SPECIALS.forEach(function (sp) {
          var at = text.indexOf(sp.text, i);
          if (at !== -1 && at < next) next = at;
        });
      }
      var chunk = text.slice(i, next);
      ordinaryPieces(chunk).forEach(function (piece) {
        if (!ordinaryIds.has(piece)) ordinaryIds.set(piece, 200 + ordinaryIds.size);
        tokens.push({ text: piece, id: ordinaryIds.get(piece), special: false });
      });
      i = next;
    }
    return tokens;
  }

  function buildTrustedTemplate(system, user) {
    var ordinaryIds = new Map();
    var raw = "<|system|>" + system + "<|user|>" + user + "<|assistant|>";
    var tokens = [special("<|system|>")]
      .concat(scan(system, false, ordinaryIds))
      .concat([special("<|user|>")])
      .concat(scan(user, false, ordinaryIds))
      .concat([special("<|assistant|>")]);
    return { raw: raw, tokens: tokens };
  }

  return { SPECIALS: SPECIALS, scan: scan, buildTrustedTemplate: buildTrustedTemplate };
});
