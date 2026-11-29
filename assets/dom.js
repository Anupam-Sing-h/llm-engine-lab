/* dom.js — tiny shared helpers for lesson widgets. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.LabDom = factory();
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";
  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, function (ch) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch];
    });
  }
  return { escapeHtml: escapeHtml };
});
