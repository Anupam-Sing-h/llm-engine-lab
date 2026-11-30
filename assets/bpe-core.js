/* bpe-core.js — pure, dependency-free tokenizer primitives for the course.
   UMD: works in the browser as window.BpeCore and in Node via require().
   The toy BPE table is hand-authored for teaching ENCODING, not a trained
   production tokenizer. The Python lab trains a real table from a corpus. */

(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.BpeCore = factory();
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var encoder = typeof TextEncoder !== "undefined" ? new TextEncoder() : null;
  var decoder = typeof TextDecoder !== "undefined" ? new TextDecoder() : null;

  function bytesToUnicode() {
    // Exact GPT-2 scheme: keep printable byte values as themselves; map the
    // remaining bytes to Unicode code points 256+ so whitespace/control bytes
    // become visible symbols (space -> Ġ, newline -> Ċ, byte 0 -> Ā).
    var bs = [];
    var i;
    for (i = 33; i <= 126; i++) bs.push(i);
    for (i = 161; i <= 172; i++) bs.push(i);
    for (i = 174; i <= 255; i++) bs.push(i);
    var cs = bs.slice();
    var n = 0;
    for (i = 0; i < 256; i++) {
      if (bs.indexOf(i) === -1) {
        bs.push(i);
        cs.push(256 + n);
        n++;
      }
    }
    var out = new Array(256);
    bs.forEach(function (b, idx) { out[b] = String.fromCharCode(cs[idx]); });
    return out;
  }

  var BYTE_SYMBOLS = bytesToUnicode();
  var SYMBOL_TO_BYTE = {};
  BYTE_SYMBOLS.forEach(function (symbol, b) { SYMBOL_TO_BYTE[symbol] = b; });

  function byteSymbols(piece) {
    if (!encoder) throw new Error("TextEncoder is required");
    return Array.from(encoder.encode(piece)).map(function (b) { return BYTE_SYMBOLS[b]; });
  }

  function symbolBytes(symbol) {
    var out = [];
    for (var i = 0; i < symbol.length; i++) {
      var b = SYMBOL_TO_BYTE[symbol.charAt(i)];
      if (b === undefined) throw new Error("symbol is not in the byte alphabet: " + symbol);
      out.push(b);
    }
    return out;
  }

  function utf8Info(text) {
    if (!encoder) throw new Error("TextEncoder is required");
    var codePoints = Array.from(text);
    return codePoints.map(function (ch) {
      var bytes = Array.from(encoder.encode(ch));
      return {
        char: ch,
        codePoint: "U+" + ch.codePointAt(0).toString(16).toUpperCase().padStart(4, "0"),
        bytes: bytes,
        hex: bytes.map(function (b) { return b.toString(16).padStart(2, "0").toUpperCase(); }).join(" "),
        binary: bytes.map(function (b) { return b.toString(2).padStart(8, "0"); }),
        symbols: bytes.map(function (b) { return BYTE_SYMBOLS[b]; })
      };
    });
  }

  function utf8Role(bytes, index) {
    var b = bytes[index];
    if (index > 0) return "continuation";
    if (b < 0x80) return "ascii";
    return "start";
  }

  // ASCII teaching pre-tokenizer. It mirrors the *shape* of GPT-2's regex
  // (contractions, optional leading space, letters/numbers/symbols/whitespace)
  // but deliberately supports only ASCII letters/numbers. Production GPT-2
  // uses Unicode properties \p{L} and \p{N}; see the primary source in class.
  var TOY_PATTERN = /'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s+(?!\S)|\s+/g;

  function toyPretokenize(text) {
    return text.match(TOY_PATTERN) || [];
  }

  // Hand-authored merge ranks. The leading-space symbol Ġ is GPT-2's visible
  // representation of byte 0x20. Order matters: lower rank is applied first.
  var TOY_MERGES = [
    ["e", "s"], ["es", "t"],
    ["l", "o"], ["lo", "w"], ["low", "e"], ["lowe", "r"], ["low", "est"],
    ["n", "e"], ["ne", "w"], ["new", "est"],
    ["w", "i"], ["wi", "d"], ["wid", "est"],
    ["Ġ", "l"], ["Ġl", "o"], ["Ġlo", "w"], ["Ġlow", "e"], ["Ġlowe", "r"], ["Ġlow", "est"],
    ["Ġ", "n"], ["Ġn", "e"], ["Ġne", "w"], ["Ġnew", "est"],
    ["Ġ", "w"], ["Ġw", "i"], ["Ġwi", "d"], ["Ġwid", "est"],
    ["Ġ", "lower"], ["Ġ", "lowest"], ["Ġ", "newest"], ["Ġ", "widest"]
  ];

  function pairKey(a, b) { return a + "\u0000" + b; }

  function mergeOnce(symbols, a, b) {
    var out = [];
    var count = 0;
    for (var i = 0; i < symbols.length;) {
      if (i < symbols.length - 1 && symbols[i] === a && symbols[i + 1] === b) {
        out.push(a + b);
        count++;
        i += 2;
      } else {
        out.push(symbols[i]);
        i++;
      }
    }
    return { symbols: out, count: count };
  }

  function rankMap(merges) {
    var ranks = {};
    merges.forEach(function (pair, rank) { ranks[pairKey(pair[0], pair[1])] = rank; });
    return ranks;
  }

  function bpeWithTrace(inputSymbols, merges) {
    var symbols = inputSymbols.slice();
    var ranks = rankMap(merges);
    var trace = [];

    while (symbols.length > 1) {
      var bestPair = null;
      var bestRank = Infinity;
      for (var i = 0; i < symbols.length - 1; i++) {
        var rank = ranks[pairKey(symbols[i], symbols[i + 1])];
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPair = [symbols[i], symbols[i + 1]];
        }
      }
      if (!bestPair) break;
      var merged = mergeOnce(symbols, bestPair[0], bestPair[1]);
      trace.push({
        rank: bestRank,
        pair: bestPair,
        count: merged.count,
        before: symbols.slice(),
        after: merged.symbols.slice()
      });
      symbols = merged.symbols;
    }
    return { symbols: symbols, trace: trace };
  }

  function symbolIdMap(merges) {
    var ids = {};
    BYTE_SYMBOLS.forEach(function (s, b) { ids[s] = b; });
    merges.forEach(function (p, rank) { ids[p[0] + p[1]] = 256 + rank; });
    return ids;
  }

  function encodeToy(text, merges, options) {
    options = options || {};
    var useMerges = merges.slice(0, options.mergeLimit === undefined ? merges.length : options.mergeLimit);
    var pieces = options.pretokenize === false ? [text] : toyPretokenize(text);
    var ids = symbolIdMap(useMerges);
    var result = pieces.map(function (piece) {
      var initial = byteSymbols(piece);
      var encoded = bpeWithTrace(initial, useMerges);
      var tokens = encoded.symbols.map(function (symbol) {
        var bytes = symbolBytes(symbol);
        return {
          symbol: symbol,
          id: ids[symbol],
          bytes: bytes,
          text: decoder ? decoder.decode(new Uint8Array(bytes)) : ""
        };
      });
      return { piece: piece, initial: initial, symbols: encoded.symbols, trace: encoded.trace, tokens: tokens };
    });
    var allBytes = [];
    result.forEach(function (p) { p.tokens.forEach(function (t) { allBytes = allBytes.concat(t.bytes); }); });
    return {
      pieces: result,
      tokenCount: result.reduce(function (n, p) { return n + p.tokens.length; }, 0),
      byteCount: allBytes.length,
      text: decoder ? decoder.decode(new Uint8Array(allBytes)) : ""
    };
  }

  return {
    BYTE_SYMBOLS: BYTE_SYMBOLS,
    TOY_MERGES: TOY_MERGES,
    bytesToUnicode: bytesToUnicode,
    byteSymbols: byteSymbols,
    symbolBytes: symbolBytes,
    utf8Info: utf8Info,
    utf8Role: utf8Role,
    toyPretokenize: toyPretokenize,
    bpeWithTrace: bpeWithTrace,
    encodeToy: encodeToy
  };
});
