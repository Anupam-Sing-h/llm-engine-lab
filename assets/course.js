(function () {
  "use strict";

  var STORAGE_KEY = "llm-engine-lab:visited:v1";
  var body = document.body;
  var pager = document.querySelector(".course-pager");
  var pageId = pager && pager.getAttribute("data-course-page");
  var links = Array.prototype.slice.call(document.querySelectorAll(".course-toc-sub[data-course-page]"));
  var known = new Set(links.map(function (link) { return link.getAttribute("data-course-page"); }));
  var toggle = document.querySelector("[data-course-menu]");
  var scrim = document.querySelector("[data-course-scrim]");
  var sidebar = document.getElementById("course-sidebar");
  var content = document.getElementById("course-content");
  var progress = document.querySelector("[data-course-progress]");
  var fill = document.querySelector("[data-course-progress-fill]");
  var total = Number((document.querySelector("[data-course-total]") || {}).textContent) || known.size;

  function readVisited() {
    try {
      var stored = JSON.parse(window.localStorage.getItem(STORAGE_KEY) || "[]");
      return new Set(Array.isArray(stored) ? stored.filter(function (id) { return known.has(id); }) : []);
    } catch (error) {
      return new Set();
    }
  }

  function saveVisited(visited) {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(Array.from(visited)));
    } catch (error) {
      /* Storage can be unavailable in private or file contexts. */
    }
  }

  function paint(visited) {
    links.forEach(function (link) {
      var done = visited.has(link.getAttribute("data-course-page"));
      link.classList.toggle("is-complete", done);
      if (done) link.setAttribute("data-complete", "true");
      else link.removeAttribute("data-complete");
    });
    if (progress) {
      var count = visited.size;
      var percent = total ? Math.round((count / total) * 100) : 0;
      progress.setAttribute("aria-valuenow", String(count));
      progress.setAttribute("aria-valuetext", count + " of " + total + " pages visited");
      progress.title = count + " of " + total + " pages visited";
      if (fill) fill.style.width = percent + "%";
    }
  }

  function setDrawer(open, returnFocus) {
    if (!toggle || !sidebar) return;
    body.classList.toggle("course-drawer-open", open);
    toggle.setAttribute("aria-expanded", String(open));
    if (scrim) scrim.hidden = !open;
    if (content) content.inert = open;
    if (open) {
      var first = sidebar.querySelector("a, button");
      if (first) first.focus();
    } else if (returnFocus) {
      toggle.focus();
    }
  }

  var visited = readVisited();
  if (pageId) visited.add(pageId);
  saveVisited(visited);
  paint(visited);

  if (toggle) {
    toggle.addEventListener("click", function () {
      setDrawer(!body.classList.contains("course-drawer-open"), true);
    });
  }
  if (scrim) scrim.addEventListener("click", function () { setDrawer(false, true); });
  if (sidebar) {
    sidebar.addEventListener("click", function (event) {
      if (event.target.closest("a") && body.classList.contains("course-drawer-open")) setDrawer(false, false);
    });
  }

  var reset = document.querySelector("[data-course-reset]");
  if (reset) {
    reset.addEventListener("click", function () {
      visited = new Set();
      saveVisited(visited);
      paint(visited);
    });
  }

  document.addEventListener("keydown", function (event) {
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === "Escape" && body.classList.contains("course-drawer-open")) {
      setDrawer(false, true);
      return;
    }
    if (body.classList.contains("course-drawer-open")) return;
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    var target = event.target instanceof Element ? event.target : null;
    if (target && target.closest("input, textarea, select, button, a, pre, summary, [role='region'], [contenteditable='true']")) return;
    var selector = event.key === "ArrowLeft" ? "[data-course-nav='prev']" : "[data-course-nav='next']";
    var link = pager && pager.querySelector(selector);
    if (link && link.tagName === "A") {
      event.preventDefault();
      link.click();
    }
  });

  window.addEventListener("resize", function () {
    if (window.innerWidth > 960 && body.classList.contains("course-drawer-open")) setDrawer(false, false);
  });
}());
