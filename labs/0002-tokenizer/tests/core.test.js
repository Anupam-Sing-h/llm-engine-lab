/* Node tests for the browser lesson's pure BPE core.
   Run from the repo root: node labs/0002-tokenizer/tests/core.test.js */
const assert = require("node:assert/strict");
const BpeCore = require("../../../assets/bpe-core.js");

assert.equal(BpeCore.BYTE_SYMBOLS[32], "Ġ", "space maps to visible GPT-2 symbol");
assert.equal(BpeCore.BYTE_SYMBOLS[10], "Ċ", "newline maps to visible symbol");
assert.equal(BpeCore.BYTE_SYMBOLS[0], "Ā", "NUL maps into the extension range");

const smile = BpeCore.utf8Info("🙂");
assert.equal(smile.length, 1, "one Unicode code point");
assert.deepEqual(smile[0].bytes, [0xf0, 0x9f, 0x99, 0x82], "correct UTF-8 bytes");
assert.equal(smile[0].codePoint, "U+1F642");

assert.deepEqual(BpeCore.toyPretokenize("lower lowest"), ["lower", " lowest"]);
assert.deepEqual(BpeCore.toyPretokenize("2+2=4"), ["2", "+", "2", "=", "4"]);

const full = BpeCore.encodeToy("lower lowest newest widest", BpeCore.TOY_MERGES);
assert.equal(full.tokenCount, 4, "all four words become one toy token each");
assert.equal(full.text, "lower lowest newest widest", "round-trip is lossless");
assert.deepEqual(full.pieces.map(p => p.tokens[0].symbol), ["lower", "Ġlowest", "Ġnewest", "Ġwidest"]);

const none = BpeCore.encodeToy("lower lowest newest widest", [], { mergeLimit: 0 });
assert.equal(none.tokenCount, 26, "zero merges means one token per UTF-8 byte");
assert.equal(none.text, "lower lowest newest widest");

const unicode = BpeCore.encodeToy("नमस्ते", [], { pretokenize: false });
assert.equal(unicode.byteCount, 18, "Hindi text is 18 UTF-8 bytes");
assert.equal(unicode.tokenCount, 18, "byte-level base vocabulary covers every byte");
assert.equal(unicode.text, "नमस्ते", "Unicode round-trip survives base bytes");

const traced = BpeCore.bpeWithTrace(["l", "o", "w", "e", "r"], BpeCore.TOY_MERGES);
assert.deepEqual(traced.symbols, ["lower"]);
assert.equal(traced.trace[0].pair.join("+"), "l+o");
assert.ok(traced.trace.some(step => step.rank === 5 && step.pair.join("+") === "lowe+r"));

assert.equal(new Set(BpeCore.BYTE_SYMBOLS).size, 256, "byte alphabet is a bijection");
for (let b = 0; b < 256; b++) {
  assert.deepEqual(BpeCore.symbolBytes(BpeCore.BYTE_SYMBOLS[b]), [b]);
}
assert.deepEqual(BpeCore.bpeWithTrace(["a", "a", "a"], [["a", "a"]]).symbols, ["aa", "a"]);
assert.equal(BpeCore.encodeToy("", []).tokenCount, 0);
assert.equal(BpeCore.encodeToy("", []).text, "");

console.log("BPE core tests passed");
