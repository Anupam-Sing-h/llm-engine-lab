import { existsSync } from 'node:fs';
import { readFile, readdir } from 'node:fs/promises';
import path, { posix } from 'node:path';
import { fileURLToPath } from 'node:url';

export const root = fileURLToPath(new URL('../', import.meta.url));
export const siteDir = fileURLToPath(new URL('./', import.meta.url));

const KINDS = new Set(['read', 'practice', 'lab', 'verify', 'capstone', 'summary', 'optional', 'reference', 'evidence']);
const KIND_LABELS = {
  read: 'Read',
  practice: 'Practice',
  lab: 'Lab',
  verify: 'Verify',
  capstone: 'Capstone',
  summary: 'Summary',
  optional: 'Optional',
  reference: 'Reference',
  evidence: 'Evidence',
};
const KIND_PREFIX = /^(?:Read|Practice|Lab|Verify|Worked example|Walkthrough|Optional lab|Optional|Case study|Capstone):\s+/i;

export const escape = (value) => String(value).replace(/[&<>"']/g, (char) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char]);

export function repoPath(value) {
  return typeof value === 'string'
    && value.split('/').every((part) => part && !part.startsWith('.') && !/[\\:]/.test(part));
}

export function outputFor(source) {
  return source.endsWith('.md') ? source.replace(/\.md$/, '.html') : source;
}

export function relativeHref(from, to) {
  return posix.relative(posix.dirname(from), to).split('/').map(encodeURIComponent).join('/');
}

export const kindLabel = (kind) => KIND_LABELS[kind] ?? 'Lesson';

export const sidebarTitle = (title) => title.replace(KIND_PREFIX, '');

export async function loadCourse({ checkFiles = true } = {}) {
  const curriculum = JSON.parse(await readFile(path.join(root, 'curriculum.json'), 'utf8'));
  const pages = JSON.parse(await readFile(path.join(siteDir, 'pages.json'), 'utf8'));
  const result = validateCurriculum(curriculum, pages, { checkFiles });
  if (result.errors.length) {
    throw new Error(`curriculum.json is invalid:\n${result.errors.map((error) => ` - ${error}`).join('\n')}`);
  }
  return result.model;
}

export function validateCurriculum(curriculum, pages = [], { checkFiles = true } = {}) {
  const errors = [];
  const warnings = [];
  const pageSet = new Set(pages);
  const ids = new Map();
  const sources = new Map();

  const need = (condition, message) => {
    if (!condition) errors.push(message);
  };

  need(curriculum && typeof curriculum === 'object', 'curriculum must be an object');
  need(curriculum?.version === 1, 'curriculum.version must be 1');
  need(typeof curriculum?.title === 'string' && curriculum.title.trim(), 'curriculum.title is required');
  need(Array.isArray(curriculum?.modules) && curriculum.modules.length > 0, 'curriculum.modules must be non-empty');

  const modules = [];
  const chain = [];
  const byId = new Map();
  const byPath = new Map();
  const moduleFirst = new Map();
  const lessonFirst = new Map();

  const claimId = (id, label) => {
    need(typeof id === 'string' && /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(id), `${label} must be a lowercase kebab-case id`);
    if (typeof id !== 'string') return;
    need(!ids.has(id), `duplicate id ${id} (${ids.get(id)} and ${label})`);
    ids.set(id, label);
  };

  const claimPath = (source, label, kind) => {
    need(repoPath(source), `${label} path must be a repository-relative path`);
    if (!repoPath(source)) return;
    need(/\.(?:md|html)$/.test(source), `${label} path must end in .md or .html`);
    need(!sources.has(source), `duplicate path ${source} (${sources.get(source)} and ${label})`);
    sources.set(source, label);
    if (checkFiles) need(existsSync(path.join(root, source)), `${label} path is missing: ${source}`);
    if (source.endsWith('.md') && pageSet.size) need(pageSet.has(source), `${label} path is not listed in site/pages.json: ${source}`);
    if (source.endsWith('.html')) need(/^(?:lessons|reference)\//.test(source), `${label} HTML path must live in lessons/ or reference/: ${source}`);
    if (kind && !KINDS.has(kind)) errors.push(`${label} has unknown kind: ${kind}`);
  };

  for (const [moduleIndex, module] of (curriculum.modules ?? []).entries()) {
    const moduleLabel = `module ${moduleIndex + 1}`;
    claimId(module.id, moduleLabel);
    need(typeof module.title === 'string' && module.title.trim(), `${moduleLabel} needs a title`);
    need(typeof module.slug === 'string' && /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(module.slug), `${moduleLabel} needs a kebab-case slug`);
    need(Array.isArray(module.lessons) && module.lessons.length > 0, `${moduleLabel} needs at least one lesson`);
    const enrichedModule = { ...module, index: moduleIndex, number: moduleIndex, lessons: [] };
    modules.push(enrichedModule);

    const moduleLessons = [];
    for (const [lessonIndex, lesson] of (module.lessons ?? []).entries()) {
      const lessonLabel = `${module.id} lesson ${lessonIndex + 1}`;
      claimId(lesson.id, lessonLabel);
      need(typeof lesson.title === 'string' && lesson.title.trim(), `${lessonLabel} needs a title`);
      need(typeof lesson.slug === 'string' && /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(lesson.slug), `${lessonLabel} needs a kebab-case slug`);
      need(Array.isArray(lesson.objectives) && lesson.objectives.length > 0, `${lessonLabel} needs objectives`);
      need(Array.isArray(lesson.takeaways) && lesson.takeaways.length > 0, `${lessonLabel} needs takeaways`);
      need(Array.isArray(lesson.prerequisites), `${lessonLabel} prerequisites must be an array`);
      need(Array.isArray(lesson.subLessons) && lesson.subLessons.length > 0, `${lessonLabel} needs at least one sub-lesson`);
      const enrichedLesson = {
        ...lesson,
        index: lessonIndex,
        number: lessonIndex + 1,
        module: enrichedModule,
        subLessons: [],
      };
      enrichedModule.lessons.push(enrichedLesson);
      moduleLessons.push(enrichedLesson);

      for (const [subIndex, sub] of (lesson.subLessons ?? []).entries()) {
        const subLabel = `${lesson.id} sub-lesson ${subIndex + 1}`;
        claimId(sub.id, subLabel);
        need(typeof sub.title === 'string' && sub.title.trim(), `${subLabel} needs a title`);
        need(typeof sub.slug === 'string' && /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(sub.slug), `${subLabel} needs a kebab-case slug`);
        claimPath(sub.path, subLabel, sub.kind);
        need(Number.isFinite(sub.minutes) && sub.minutes > 0, `${subLabel} needs a positive minutes value`);
        const enrichedSub = {
          ...sub,
          source: sub.path,
          output: repoPath(sub.path) ? outputFor(sub.path) : sub.path,
          module: enrichedModule,
          lesson: enrichedLesson,
          moduleIndex,
          lessonIndex,
          subIndex,
          position: chain.length + 1,
        };
        enrichedLesson.subLessons.push(enrichedSub);
        chain.push(enrichedSub);
        byId.set(sub.id, enrichedSub);
        byPath.set(sub.path, enrichedSub);
        if (!moduleFirst.has(module.id)) moduleFirst.set(module.id, enrichedSub);
        if (!lessonFirst.has(lesson.id)) lessonFirst.set(lesson.id, enrichedSub);
      }
    }

    const lessonSlugs = moduleLessons.map((lesson) => lesson.slug);
    const duplicateLessonSlugs = lessonSlugs.filter((slug, index) => lessonSlugs.indexOf(slug) !== index);
    if (duplicateLessonSlugs.length) errors.push(`${moduleLabel} has duplicate lesson slugs: ${[...new Set(duplicateLessonSlugs)].join(', ')}`);
  }

  const duplicateSubSlugs = chain.map((page) => page.slug).filter((slug, index, all) => all.indexOf(slug) !== index);
  if (duplicateSubSlugs.length) errors.push(`duplicate sub-lesson slugs: ${[...new Set(duplicateSubSlugs)].join(', ')}`);

  const total = chain.length;
  chain.forEach((page, index) => {
    page.total = total;
    page.prev = chain[index - 1] ?? null;
    page.next = chain[index + 1] ?? null;
    const position = index + 1;
    const backwards = (page.lesson.prerequisites ?? []).filter((id) => {
      const prerequisite = byId.get(id);
      return prerequisite && prerequisite.position >= position;
    });
    if (backwards.length) errors.push(`${page.id} lists a prerequisite that is not earlier in the chain: ${backwards.join(', ')}`);
  });

  for (const page of chain) {
    for (const prerequisite of page.lesson.prerequisites ?? []) {
      need(byId.has(prerequisite), `${page.id} has an unknown prerequisite: ${prerequisite}`);
    }
  }

  const references = [];
  for (const [index, reference] of (curriculum.reference ?? []).entries()) {
    const label = `reference ${index + 1}`;
    claimId(reference.id, label);
    need(typeof reference.title === 'string' && reference.title.trim(), `${label} needs a title`);
    need(typeof reference.slug === 'string' && /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(reference.slug), `${label} needs a kebab-case slug`);
    claimPath(reference.path, label, reference.kind);
    references.push({ ...reference, output: repoPath(reference.path) ? outputFor(reference.path) : reference.path });
  }

  if (pageSet.size) {
    const covered = new Set([...sources.keys()]);
    for (const published of pages) {
      if (!covered.has(published)) warnings.push(`site/pages.json lists a page outside the manifest: ${published}`);
    }
  }

  if (chain.length) {
    for (const page of chain) {
      need(page.prev !== null || page.position === 1, `${page.id} is not the first page but has no previous page`);
      need(page.next !== null || page.position === total, `${page.id} is not the last page but has no next page`);
    }
  }

  const model = {
    curriculum,
    modules,
    chain,
    byId,
    byPath,
    references,
    moduleFirst,
    lessonFirst,
    total,
    moduleOutput: (module) => moduleFirst.get(module.id)?.output,
    lessonOutput: (lesson) => lessonFirst.get(lesson.id)?.output,
  };
  model.errors = errors;
  model.warnings = warnings;
  return { errors, warnings, model };
}

const escapeAttr = escape;

export function renderSkip() {
  return `<a class="course-skip" href="#course-content">Skip to lesson</a>`;
}

export function renderTopbar(page, from) {
  return `<header class="course-topbar">
  <div class="course-topbar-inner">
    <button class="course-menu-toggle" type="button" aria-controls="course-sidebar" aria-expanded="false" data-course-menu>
      <span class="course-menu-icon" aria-hidden="true"></span>Contents
    </button>
    <a class="course-brand" href="${escapeAttr(relativeHref(from, 'index.html'))}">LLM Engine Lab</a>
    <p class="course-position" aria-live="polite">Part <strong data-course-position>${page.position}</strong> of <span data-course-total>${page.total}</span></p>
    <div class="course-progress" role="progressbar" aria-label="Pages visited" aria-valuemin="0" aria-valuemax="${page.total}" aria-valuenow="1" data-course-progress>
      <span class="course-progress-fill" style="width:${100 / page.total}%" data-course-progress-fill></span>
    </div>
  </div>
</header>`;
}

export function renderSidebar(model, current, from) {
  const sections = model.modules.map((module) => {
    const moduleHref = relativeHref(from, model.moduleOutput(module));
    const lessons = module.lessons.map((lesson) => {
      const lessonHref = relativeHref(from, model.lessonOutput(lesson));
      const subs = lesson.subLessons.map((page) => {
        const isCurrent = page.id === current.id;
        return `<li><a class="course-toc-sub${isCurrent ? ' is-current' : ''}" href="${escapeAttr(relativeHref(from, page.output))}" data-course-page="${escapeAttr(page.id)}"${isCurrent ? ' aria-current="page"' : ''}>
          <span class="course-toc-kind">${escape(kindLabel(page.kind))}</span>
          <span class="course-toc-label">${escape(sidebarTitle(page.title))}</span>
          <span class="course-toc-min">${page.minutes} min</span>
        </a></li>`;
      }).join('\n');
      return `<li class="course-toc-lesson">
        <a class="course-toc-lesson-title" href="${escapeAttr(lessonHref)}">${escape(lesson.title)}</a>
        <ol class="course-toc-sublist">
${subs}
        </ol>
      </li>`;
    }).join('\n');
    return `<section class="course-toc-module">
      <a class="course-toc-module-title" href="${escapeAttr(moduleHref)}"><span class="course-toc-index">${String(module.number).padStart(2, '0')}</span>${escape(module.title)}</a>
      <ol class="course-toc-lessons">
${lessons}
      </ol>
    </section>`;
  }).join('\n');

  const references = model.references.length ? `<section class="course-toc-module course-toc-reference">
    <p class="course-toc-module-title"><span class="course-toc-index">Ref</span>Reference shelf</p>
    <ul class="course-toc-reflist">
${model.references.map((reference) => `<li><a href="${escapeAttr(relativeHref(from, reference.output))}" data-course-reference="${escapeAttr(reference.id)}">${escape(reference.title)}</a></li>`).join('\n')}
    </ul>
  </section>` : '';

  return `<aside class="course-sidebar" id="course-sidebar" aria-label="Course contents">
  <nav class="course-sidebar-nav" aria-label="Course contents">
${sections}
${references}
  </nav>
  <div class="course-sidebar-foot">
    <a href="${escapeAttr(relativeHref(from, 'index.html'))}">Course home</a>
    <button class="course-reset" type="button" data-course-reset>Reset progress</button>
  </div>
</aside>`;
}

export function renderBreadcrumbs(page, from, model) {
  const moduleHref = relativeHref(from, model.moduleOutput(page.module));
  const lessonHref = relativeHref(from, model.lessonOutput(page.lesson));
  return `<nav class="course-breadcrumbs" aria-label="Breadcrumb">
  <ol>
    <li><a href="${escapeAttr(relativeHref(from, 'index.html'))}">Course</a></li>
    <li><a href="${escapeAttr(moduleHref)}">${escape(page.module.title)}</a></li>
    <li><a href="${escapeAttr(lessonHref)}">${escape(page.lesson.title)}</a></li>
    <li><span aria-current="page">${escape(page.title)}</span></li>
  </ol>
</nav>`;
}

export function renderBrief(page, from, model) {
  const prerequisites = page.lesson.prerequisites ?? [];
  const prereqLinks = prerequisites.length
    ? prerequisites.map((id) => {
      const prerequisite = model.byId.get(id);
      return prerequisite
        ? `<a href="${escapeAttr(relativeHref(from, prerequisite.output))}">${escape(sidebarTitle(prerequisite.title))}</a>`
        : escape(id);
    }).join(', ')
    : 'No prerequisites. Start here.';
  return `<aside class="course-brief" aria-labelledby="course-brief-title">
  <p class="course-brief-kicker">Lesson ${page.module.number}.${page.lesson.number} · ${escape(kindLabel(page.kind))} · ${page.minutes} min</p>
  <h2 class="course-brief-title" id="course-brief-title">What you will learn</h2>
  <ul class="course-objectives">
${page.lesson.objectives.map((objective) => `    <li>${escape(objective)}</li>`).join('\n')}
  </ul>
  <p class="course-prereqs"><strong>Before this:</strong> ${prereqLinks}</p>
</aside>`;
}

export function renderTakeaways(page) {
  return `<aside class="course-takeaways" aria-labelledby="course-takeaways-title">
  <h2 id="course-takeaways-title">Key takeaways</h2>
  <ul>
${page.lesson.takeaways.map((takeaway) => `    <li>${escape(takeaway)}</li>`).join('\n')}
  </ul>
</aside>`;
}

function pagerContext(page) {
  return `${page.lesson.title}`;
}

export function renderPager(page, from) {
  const previous = page.prev
    ? `<a class="course-pager-link course-pager-prev" data-course-nav="prev" rel="prev" href="${escapeAttr(relativeHref(from, page.prev.output))}">
      <span class="course-pager-kicker">Previous</span>
      <span class="course-pager-title">${escape(page.prev.title)}</span>
      <span class="course-pager-context">${escape(pagerContext(page.prev))}</span>
    </a>`
    : `<span class="course-pager-link course-pager-prev is-edge" data-course-nav="start">
      <span class="course-pager-title">Start of course</span>
    </span>`;
  const next = page.next
    ? `<a class="course-pager-link course-pager-next" data-course-nav="next" rel="next" href="${escapeAttr(relativeHref(from, page.next.output))}">
      <span class="course-pager-kicker">Next</span>
      <span class="course-pager-title">${escape(page.next.title)}</span>
      <span class="course-pager-context">${escape(pagerContext(page.next))}</span>
    </a>`
    : `<span class="course-pager-link course-pager-next is-edge is-complete" data-course-nav="end">
      <span class="course-pager-title">Course complete.</span>
      <span class="course-pager-context">You reached the end of the path</span>
    </span>`;
  return `<nav class="course-pager" aria-label="Lesson navigation" data-course-page="${escapeAttr(page.id)}">
  ${previous}
  <a class="course-pager-home" href="${escapeAttr(relativeHref(from, 'index.html'))}">Course home</a>
  ${next}
</nav>`;
}

export function renderShellOpen(model, page, from, { mainClass = 'course-main' } = {}) {
  return `${renderSkip()}
${renderTopbar(page, from)}
<div class="course-scrim" hidden data-course-scrim></div>
<div class="course-layout">
${renderSidebar(model, page, from)}
<main class="${mainClass}" id="course-content" tabindex="-1">
${renderBreadcrumbs(page, from, model)}`;
}

export function renderShellClose(model, page, from, { markdown = false } = {}) {
  const footer = markdown ? `
  <footer class="reading-footer">
    <a href="${escapeAttr(relativeHref(from, 'index.html'))}">Course home</a>
    <a href="https://github.com/Anupam-Sing-h/llm-engine-lab/blob/main/${page.source.split('/').map(encodeURIComponent).join('/')}" data-markdown-source>View Markdown source on GitHub</a>
  </footer>` : '';
  return `${renderTakeaways(page)}
${renderPager(page, from)}${footer}
</main>
</div>
<script src="${escapeAttr(relativeHref(from, 'assets/course.js'))}" defer></script>`;
}

export function renderHomePath(model) {
  return `<nav class="course-path" aria-label="Course modules" style="--module-count:${model.modules.length}">
${model.modules.map((module) => `    <a href="#phase-${module.number}"><strong>${module.number}</strong>${escape(module.title)}</a>`).join('\n')}
  </nav>`;
}

export function renderHomeMap(model) {
  const totalMinutes = model.chain.reduce((sum, page) => sum + page.minutes, 0);
  const hours = Math.round(totalMinutes / 60);
  const first = model.chain[0];
  const last = model.chain[model.chain.length - 1];
  const cards = model.modules.map((module) => {
    const moduleHref = module.lessons[0].subLessons[0].output;
    const lessons = module.lessons.map((lesson) => {
      const lessonHref = lesson.subLessons[0].output;
      const subs = lesson.subLessons.map((page) => `<li><a class="home-sub home-sub-${escapeAttr(page.kind)}" href="${escapeAttr(page.output)}"><span class="home-sub-kind">${escape(kindLabel(page.kind))}</span><span class="home-sub-title">${escape(sidebarTitle(page.title))}</span><span class="home-sub-min">${page.minutes}m</span></a></li>`).join('\n');
      return `<li class="home-lesson">
        <div class="home-lesson-row">
          <a class="home-lesson-link" href="${escapeAttr(lessonHref)}">${escape(lesson.title)}</a>
          <span class="home-lesson-meta">${lesson.subLessons.length === 1 ? '1 page' : `${lesson.subLessons.length} pages`}</span>
        </div>
        <ul class="home-subs">
${subs}
        </ul>
      </li>`;
    }).join('\n');
    return `<article class="home-module" id="phase-${module.number}" data-number="${String(module.number).padStart(2, '0')}">
      <header class="home-module-head">
        <span class="home-module-index" aria-hidden="true">${String(module.number).padStart(2, '0')}</span>
        <div>
          <h3><a href="${escapeAttr(moduleHref)}">${escape(module.title)}</a></h3>
          <p>${escape(module.summary ?? '')}</p>
        </div>
      </header>
      <ol class="home-module-lessons">
${lessons}
      </ol>
    </article>`;
  }).join('\n');

  return `<div class="home-map">
    <p class="home-map-stats"><span><strong>${model.modules.length}</strong> modules</span><span><strong>${model.total}</strong> pages</span><span><strong>${hours}</strong> hours of guided work</span></p>
    <div class="home-map-grid">
${cards}
    </div>
    <p class="home-map-cta"><a class="btn" href="${escapeAttr(first.output)}">Begin the path</a> <a class="btn secondary" href="${escapeAttr(last.output)}">See the finish</a></p>
  </div>`;
}

export async function validateBuiltChain(model, dist = path.join(siteDir, 'dist')) {
  const marker = path.join(dist, 'course-build.json');
  let markerData;
  try {
    markerData = JSON.parse(await readFile(marker, 'utf8'));
  } catch (error) {
    return { checked: 0, errors: [`Cannot read course-build.json. Run the site build first. ${error.message}`] };
  }
  const errors = [];
  if (markerData?.subLessons !== model.total) {
    errors.push(`course-build.json records ${markerData?.subLessons ?? 'no'} sub-lessons, manifest has ${model.total}`);
  }
  const seen = new Set();
  const files = [];
  const walk = async (folder) => {
    for (const entry of await readdir(folder, { withFileTypes: true })) {
      const full = path.join(folder, entry.name);
      if (entry.isDirectory()) await walk(full);
      else if (entry.name.endsWith('.html')) files.push(full);
    }
  };
  await walk(dist);

  for (const file of files) {
    const relative = path.relative(dist, file).split(path.sep).join('/');
    const html = await readFile(file, 'utf8');
    const pagers = [...html.matchAll(/<nav\b[^>]*class="course-pager"[^>]*>[\s\S]*?<\/nav>/gi)];
    if (!pagers.length) continue;
    if (pagers.length !== 1) errors.push(`${relative}: expected exactly one course pager`);
    const [nav] = pagers[0];
    const structural = [
      ['breadcrumb', 'class="course-breadcrumbs"'],
      ['objectives', 'class="course-brief"'],
      ['takeaways', 'class="course-takeaways"'],
      ['course content target', 'id="course-content"'],
      ['current sidebar entry', 'class="course-toc-sub is-current"'],
      ['sidebar current state', 'aria-current="page"'],
      ['progress indicator', 'data-course-progress'],
    ];
    for (const [label, marker] of structural) {
      if (!html.includes(marker)) errors.push(`${relative}: missing ${label}`);
    }
    const openTag = nav.slice(0, nav.indexOf('>') + 1);
    const id = /data-course-page="([^"]+)"/.exec(openTag)?.[1];
    const expected = id ? model.byId.get(id) : null;
    if (!expected) {
      errors.push(`${relative}: pager references unknown page ${id ?? '(missing id)'}`);
      continue;
    }
    seen.add(expected.id);
    if (relative !== expected.output) errors.push(`${relative}: pager for ${expected.id} is on the wrong page (expected ${expected.output})`);

    for (const [direction, edge, target] of [
      ['prev', 'start', expected.prev],
      ['next', 'end', expected.next],
    ]) {
      const links = [...nav.matchAll(new RegExp(`<a\\b[^>]*data-course-nav="${direction}"[^>]*>`, 'g'))];
      const edgeState = new RegExp(`<span\\b[^>]*data-course-nav="${edge}"[^>]*>`).test(nav);
      if (!target) {
        if (links.length || !edgeState || (edge === 'end' && !nav.includes('>Course complete.</span>'))) {
          errors.push(`${relative}: expected the ${edge} state without a ${direction} link`);
        }
        continue;
      }
      if (links.length !== 1 || edgeState) {
        errors.push(`${relative}: expected exactly one ${direction} link without the ${edge} state`);
        continue;
      }
      const href = /href="([^"]+)"/.exec(links[0][0])?.[1];
      const expectedHref = escapeAttr(relativeHref(relative, target.output));
      if (href !== expectedHref) errors.push(`${relative}: ${direction} link points to ${href || '(none)'}, expected ${expectedHref}`);
    }
  }

  for (const page of model.chain) {
    if (!seen.has(page.id)) errors.push(`${page.output}: no generated pager found`);
  }
  return { checked: seen.size, errors };
}
