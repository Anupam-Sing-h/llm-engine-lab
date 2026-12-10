import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import {
  renderShellClose, renderShellOpen, renderBrief, root, siteDir,
  validateBuiltChain, validateCurriculum,
} from './course.mjs';

const curriculum = JSON.parse(await readFile(path.join(root, 'curriculum.json'), 'utf8'));
const pages = JSON.parse(await readFile(path.join(siteDir, 'pages.json'), 'utf8'));

const clone = () => structuredClone(curriculum);
const errorsOf = (manifest, options) => validateCurriculum(manifest, pages, options).errors;

test('the real manifest validates with files and pages.json', () => {
  const { errors, model } = validateCurriculum(curriculum, pages, { checkFiles: true });
  assert.deepEqual(errors, []);
  assert.equal(model.chain.length, 43);
  assert.equal(model.chain[0].source, 'lessons/0001-what-actually-happens-when-you-run-a-model.html');
  assert.equal(model.chain[0].prev, null);
  assert.equal(model.chain.at(-1).next, null);
  assert.equal(model.chain[0].position, 1);
  assert.equal(model.chain.at(-1).position, model.chain.length);
});

test('every page links to the next page and back again', () => {
  const { model } = validateCurriculum(curriculum, pages, { checkFiles: false });
  for (const [index, page] of model.chain.entries()) {
    assert.equal(page.prev, model.chain[index - 1] ?? null, `${page.id} prev`);
    assert.equal(page.next, model.chain[index + 1] ?? null, `${page.id} next`);
    if (page.next) assert.equal(page.next.prev, page, `${page.next.id} back-link`);
  }
});

test('duplicate ids are rejected', () => {
  const manifest = clone();
  manifest.modules[0].lessons[0].subLessons[0].id = manifest.modules[0].lessons[1].subLessons[0].id;
  assert.match(errorsOf(manifest, { checkFiles: false }).join('\n'), /duplicate id/);
});

test('missing source files are rejected', () => {
  const manifest = clone();
  manifest.modules[0].lessons[0].subLessons[0].path = 'phase-0-foundations/missing-page.md';
  assert.match(errorsOf(manifest, { checkFiles: true }).join('\n'), /path is missing/);
});

test('markdown pages must be listed in pages.json', () => {
  const target = 'phase-0-foundations/README.md';
  const { errors } = validateCurriculum(curriculum, pages.filter((page) => page !== target), { checkFiles: false });
  assert.match(errors.join('\n'), /not listed in site\/pages\.json/);
});

test('duplicate source paths are rejected', () => {
  const manifest = clone();
  const first = manifest.modules[0].lessons[0].subLessons[0].path;
  manifest.modules[0].lessons[1].subLessons[0].path = first;
  assert.match(errorsOf(manifest, { checkFiles: false }).join('\n'), /duplicate path/);
});

test('unknown prerequisites are rejected', () => {
  const manifest = clone();
  manifest.modules[0].lessons[1].prerequisites = ['m9-l9-s9'];
  assert.match(errorsOf(manifest, { checkFiles: false }).join('\n'), /unknown prerequisite/);
});

test('prerequisites must come earlier in the chain', () => {
  const manifest = clone();
  const firstLesson = manifest.modules[0].lessons[0];
  firstLesson.prerequisites = [firstLesson.subLessons[0].id];
  assert.match(errorsOf(manifest, { checkFiles: false }).join('\n'), /not earlier in the chain/);
});

test('HTML sources must live in lessons/ or reference/', () => {
  const manifest = clone();
  manifest.modules[0].lessons[0].subLessons[0].path = 'index.html';
  assert.match(errorsOf(manifest, { checkFiles: false }).join('\n'), /HTML path must live/);
});

test('the built chain rejects a Previous link on the first page and a wrong Next URL', async () => {
  const dist = await mkdtemp(path.join(tmpdir(), 'course-chain-'));
  try {
    const { model } = validateCurriculum(curriculum, pages, { checkFiles: false });
    await writeFile(path.join(dist, 'course-build.json'), JSON.stringify({ subLessons: model.total }));
    const htmlFor = (page) => [
      renderShellOpen(model, page, page.output),
      renderBrief(page, page.output, model),
      renderShellClose(model, page, page.output),
    ].join('\n');
    for (const page of model.chain) {
      const destination = path.join(dist, page.output);
      await mkdir(path.dirname(destination), { recursive: true });
      await writeFile(destination, htmlFor(page));
    }
    assert.deepEqual((await validateBuiltChain(model, dist)).errors, []);

    const first = model.chain[0];
    const broken = htmlFor(first)
      .replace('</nav>\n</main>', '<a data-course-nav="prev" href="../index.html">Previous</a></nav>\n</main>')
      .replace(/(data-course-nav="next" rel="next" href=")[^"]+/, '$1../index.html');
    await writeFile(path.join(dist, first.output), broken);
    const { errors } = await validateBuiltChain(model, dist);
    assert.match(errors.join('\n'), /expected the start state without a prev link/);
    assert.match(errors.join('\n'), /next link points to \.\.\/index\.html/);
  } finally {
    await rm(dist, { recursive: true, force: true });
  }
});
