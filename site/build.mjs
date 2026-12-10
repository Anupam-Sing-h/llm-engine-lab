import { createHash } from 'node:crypto';
import { cp, mkdir, readFile, readdir, realpath, rm, writeFile } from 'node:fs/promises';
import { statSync } from 'node:fs';
import path, { posix } from 'node:path';
import { fileURLToPath } from 'node:url';
import GithubSlugger from 'github-slugger';
import MarkdownIt from 'markdown-it';
import { parse } from 'parse5';
import * as course from './course.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const realRoot = await realpath(root);
const site = new URL('./', import.meta.url);
const pagesBase = new URL('https://anupam-sing-h.github.io/llm-engine-lab/');
const githubBase = new URL('https://github.com/Anupam-Sing-h/llm-engine-lab/');
const githubMain = /^\/Anupam-Sing-h\/llm-engine-lab\/(blob|tree)\/main\/(.*)$/i;
const escape = (value) => String(value).replace(/[&<>"']/g, (char) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char]);

function repoPath(value) {
  return typeof value === 'string'
    && value.split('/').every((part) => part && !part.startsWith('.') && !/[\\:]/.test(part));
}

async function listStatic(folder, extensions) {
  const entries = await readdir(path.join(root, folder), { withFileTypes: true });
  return entries.filter((entry) => entry.isFile() && !entry.name.startsWith('.')
    && extensions.includes(posix.extname(entry.name)))
    .map((entry) => posix.join(folder, entry.name)).sort();
}

function relativeHref(from, to) {
  return posix.relative(posix.dirname(from), to).split('/').map(encodeURIComponent).join('/');
}

function githubSource(source, view = 'blob') {
  return new URL(`${view}/main/${source.split('/').map(encodeURIComponent).join('/')}`, githubBase).href;
}

function rewriteLink(href, source, output, routes, versionedAssets) {
  if (!href || href.startsWith('#')) return href;
  const url = URL.parse(href, new URL(source, pagesBase));
  if (!url) return href;

  const githubMatch = url.origin === githubBase.origin ? githubMain.exec(url.pathname) : null;
  let requested;
  try {
    if (githubMatch) {
      requested = decodeURIComponent(githubMatch[2]);
      if (githubMatch[1].toLowerCase() === 'tree') requested = posix.join(requested, 'README.md');
    } else if (url.origin === pagesBase.origin && url.pathname.startsWith(pagesBase.pathname)) {
      requested = decodeURIComponent(url.pathname.slice(pagesBase.pathname.length)) || 'index.html';
      if (requested.endsWith('/')) requested += 'README.md';
    } else {
      return href;
    }
  } catch {
    return href;
  }
  if (!repoPath(requested)) return href;

  const published = routes.get(requested);
  if (published) {
    const asset = versionedAssets.get(published);
    if (asset) url.searchParams.set('v', asset.version);
    return `${relativeHref(output, published)}${url.search}${url.hash}`;
  }
  if (githubMatch || !source.endsWith('.md')) return href;

  const target = statSync(path.join(root, requested), { throwIfNoEntry: false });
  if (!target) return href;
  return `${githubSource(requested, target.isDirectory() ? 'tree' : 'blob')}${url.search}${url.hash}`;
}

function* elements(node) {
  for (const child of node.childNodes ?? []) {
    if (child.tagName) yield child;
    yield* elements(child);
  }
}

function rewriteHtmlLinks(html, source, output, routes, versionedAssets) {
  const doc = parse(html, { sourceCodeLocationInfo: true, scriptingEnabled: false });
  const changes = [];
  for (const element of elements(doc)) {
    if (element.attrs.some((attr) => attr.name === 'data-markdown-source')) continue;
    for (const attr of element.attrs) {
      if (attr.name !== 'href' && attr.name !== 'src') continue;
      const location = element.sourceCodeLocation?.attrs?.[attr.name];
      if (!location) continue;
      const value = rewriteLink(attr.value, source, output, routes, versionedAssets);
      if (value !== attr.value) {
        const { startOffset, endOffset } = location;
        changes.push({ startOffset, endOffset, text: `${attr.name}="${escape(value)}"` });
      }
    }
  }
  return applyEdits(html, changes);
}

function applyEdits(html, edits) {
  for (const { startOffset, endOffset, text } of edits.sort((a, b) => b.startOffset - a.startOffset || b.endOffset - a.endOffset)) {
    html = html.slice(0, startOffset) + text + html.slice(endOffset);
  }
  return html;
}

function textOf(node) {
  if (node.nodeName === '#text') return node.value;
  return (node.childNodes ?? []).map(textOf).join('');
}

function classList(element) {
  return (element.attrs.find((attr) => attr.name === 'class')?.value ?? '').split(/\s+/).filter(Boolean);
}

function miniToc(headings, className = 'reading-toc course-mini-toc') {
  if (!headings.length) return '';
  const items = headings.map(({ label, id, tag }) => `<li class="reading-${tag}"><a href="#${encodeURIComponent(id)}">${escape(label)}</a></li>`).join('\n');
  return `<details class="${className}"><summary>On this page</summary>
    <nav aria-label="On this page"><ul>${items}</ul></nav>
  </details>`;
}

function replaceRegion(html, name, content) {
  const pattern = new RegExp(`<!-- ${name}:start -->[\\s\\S]*?<!-- ${name}:end -->`);
  if (!pattern.test(html)) throw new Error(`index.html is missing the ${name} region`);
  return html.replace(pattern, () => `<!-- ${name}:start -->\n${content}\n<!-- ${name}:end -->`);
}

function injectHome(html, model) {
  const start = course.relativeHref('index.html', model.chain[0].output);
  html = replaceRegion(html, 'course-start', `<a class="btn" href="${escape(start)}">Start the course</a>`);
  html = replaceRegion(html, 'course-path', course.renderHomePath(model));
  return replaceRegion(html, 'course-map', course.renderHomeMap(model));
}

function injectCourseShell(html, page, output, model) {
  const doc = parse(html, { sourceCodeLocationInfo: true, scriptingEnabled: false });
  const body = elements(doc).find((element) => element.tagName === 'body');
  const article = elements(doc).find((element) => element.tagName === 'article' && classList(element).includes('lesson'));
  if (!body?.sourceCodeLocation?.startTag || !body.sourceCodeLocation.endTag || !article) return html;

  const edits = [];
  const headings = elements(article).filter((element) => element.tagName === 'h2' || element.tagName === 'h3');
  const existingIds = new Set(elements(doc).map((element) => element.attrs.find((attr) => attr.name === 'id')?.value).filter(Boolean));
  const slugger = new GithubSlugger();
  const tocHeadings = [];
  for (const heading of headings) {
    const label = textOf(heading).trim().replace(/\s+/g, ' ');
    if (!label) continue;
    let id = heading.attrs.find((attr) => attr.name === 'id')?.value;
    if (!id) {
      id = slugger.slug(label);
      while (existingIds.has(id)) id = slugger.slug(`${label} section`);
      existingIds.add(id);
      const location = heading.sourceCodeLocation?.startTag;
      if (location) edits.push({ startOffset: location.endOffset - 1, endOffset: location.endOffset - 1, text: ` id="${escape(id)}"` });
    }
    tocHeadings.push({ label, id, tag: heading.tagName });
  }

  const firstH2 = headings.find((heading) => heading.tagName === 'h2');
  const insertAt = firstH2?.sourceCodeLocation?.startTag?.startOffset ?? article.sourceCodeLocation?.startTag?.endOffset;
  if (insertAt !== undefined) {
    edits.push({
      startOffset: insertAt,
      endOffset: insertAt,
      text: `\n${course.renderBrief(page, output, model)}\n${miniToc(tocHeadings)}\n`,
    });
  }
  edits.push({
    startOffset: body.sourceCodeLocation.startTag.endOffset,
    endOffset: body.sourceCodeLocation.startTag.endOffset,
    text: `\n${course.renderShellOpen(model, page, output)}\n`,
  });
  const articleEnd = article.sourceCodeLocation?.endTag?.endOffset ?? body.sourceCodeLocation.endTag.startOffset;
  edits.push({
    startOffset: articleEnd,
    endOffset: articleEnd,
    text: `\n${course.renderShellClose(model, page, output)}\n`,
  });
  return applyEdits(html, edits);
}

const markdown = new MarkdownIt({ html: true, linkify: true });
markdown.renderer.rules.html_inline = (tokens, index) => escape(tokens[index].content);
markdown.renderer.rules.html_block = (tokens, index) => tokens[index].content.split('\n').map((line) => {
  const tag = line.trim();
  if (tag === '<details>' || tag === '</details>') return tag;
  const summary = /^<summary>([^<]*)<\/summary>$/.exec(tag);
  return summary ? `<summary>${escape(summary[1])}</summary>` : escape(line);
}).join('\n');
markdown.renderer.rules.table_open = () => '<div class="reading-table" tabindex="0" role="region" aria-label="Scrollable table"><table>\n';
markdown.renderer.rules.table_close = () => '</table></div>\n';

function headingText(tokens) {
  return tokens.map((token) => token.children ? headingText(token.children) : token.content).join('');
}

function renderMarkdown(content, source, output, page, model) {
  const env = {};
  const tokens = markdown.parse(content, env);
  const slugger = new GithubSlugger();
  const headings = [];
  for (let index = 0; index < tokens.length; index++) {
    const token = tokens[index];
    if (token.type !== 'heading_open') continue;
    const label = headingText(tokens[index + 1].children);
    const id = slugger.slug(label);
    token.attrSet('id', id);
    headings.push({ label, id, tag: token.tag });
  }
  if (tokens[0]?.tag !== 'h1') throw new Error(`Expected a top-level title in ${source}`);

  const render = (items) => markdown.renderer.render(items, markdown.options, env);
  const title = headings[0].label;
  const sectionHeadings = headings.filter(({ tag }) => tag === 'h2' || tag === 'h3');
  const toc = miniToc(sectionHeadings, page ? undefined : 'reading-toc');
  const body = render(tokens.slice(3));
  if (!page) {
    return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${escape(title)} | LLM Engine Lab</title>
  <link rel="stylesheet" href="${relativeHref(output, 'assets/course.css')}">
  <link rel="stylesheet" href="${relativeHref(output, 'assets/reading.css')}">
</head>
<body>
  <a class="reading-skip" href="#reading-content">Skip to chapter</a>
  <header class="reading-nav">
    <nav aria-label="Course">
      <a class="reading-brand" href="${relativeHref(output, 'index.html')}">LLM Engine Lab</a>
      <a href="${relativeHref(output, 'ROADMAP.html')}">Roadmap</a>
      <a href="${relativeHref(output, 'resources/labs-and-results.html')}">Labs and results</a>
      <a href="${relativeHref(output, 'resources/inference-glossary.html')}">Glossary</a>
      <a href="${relativeHref(output, 'resources/reading-list.html')}">Reading list</a>
    </nav>
  </header>
  <main class="reading" id="reading-content" tabindex="-1">
    ${render(tokens.slice(0, 3))}
    ${toc}
    <article aria-labelledby="${escape(headings[0].id)}">
      ${body}
    </article>
    <footer class="footer-nav reading-footer">
      <a href="${relativeHref(output, 'index.html')}">Course home</a>
      <a href="${githubSource(source)}" data-markdown-source>View Markdown source on GitHub</a>
    </footer>
  </main>
</body>
</html>
`;
  }
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${escape(title)} | LLM Engine Lab</title>
  <link rel="stylesheet" href="${relativeHref(output, 'assets/course.css')}">
  <link rel="stylesheet" href="${relativeHref(output, 'assets/reading.css')}">
</head>
<body>
${course.renderShellOpen(model, page, output, { mainClass: 'course-main reading' })}
    ${render(tokens.slice(0, 3))}
    ${course.renderBrief(page, output, model)}
    ${toc}
    <article aria-labelledby="${escape(headings[0].id)}">
      ${body}
    </article>
${course.renderShellClose(model, page, output, { markdown: true })}
</body>
</html>
`;
}

const sources = JSON.parse(await readFile(new URL('pages.json', site), 'utf8'));
if (!Array.isArray(sources) || !sources.length || new Set(sources).size !== sources.length
    || !sources.every((source) => repoPath(source) && source.endsWith('.md'))) {
  throw new Error('pages.json must list unique repository-relative Markdown paths');
}
const model = await course.loadCourse();

const staticPages = ['index.html', ...await listStatic('lessons', ['.html']), ...await listStatic('reference', ['.html'])];
const assets = await listStatic('assets', ['.css', '.js', '.png', '.webp', '.jpg', '.jpeg', '.svg', '.woff2']);
const versionedAssets = new Map();
for (const file of assets.filter((asset) => /\.(css|js)$/.test(asset))) {
  const content = await readFile(path.join(root, file));
  const version = createHash('sha256').update(content).digest('hex').slice(0, 12);
  versionedAssets.set(file, { content, version });
}
const routes = new Map([...staticPages, ...assets].map((file) => [file, file]));
for (const source of sources) {
  const output = source.replace(/\.md$/, '.html');
  if (routes.has(output)) throw new Error(`Markdown output would shadow ${output}`);
  routes.set(source, output);
  routes.set(output, output);
}

const pages = new Map();
for (const file of staticPages) {
  let html = await readFile(path.join(root, file), 'utf8');
  if (file === 'index.html') html = injectHome(html, model);
  const page = model.byPath.get(file);
  if (page) html = injectCourseShell(html, page, file, model);
  pages.set(file, rewriteHtmlLinks(html, file, file, routes, versionedAssets));
}
for (const source of sources) {
  const output = routes.get(source);
  const filename = path.join(realRoot, source);
  if (await realpath(filename) !== filename) throw new Error(`Markdown source must not redirect to another path: ${source}`);
  const page = model.byPath.get(source);
  const html = renderMarkdown(await readFile(filename, 'utf8'), source, output, page, model);
  pages.set(output, rewriteHtmlLinks(html, source, output, routes, versionedAssets));
}

const outputRoot = path.join(await realpath(fileURLToPath(site)), 'dist');
if (path.dirname(path.dirname(outputRoot)) !== realRoot) {
  throw new Error(`Build output must be inside the repository: ${outputRoot}`);
}
await rm(outputRoot, { recursive: true, force: true });
for (const [file, html] of pages) {
  const destination = path.join(outputRoot, file);
  await mkdir(path.dirname(destination), { recursive: true });
  await writeFile(destination, html);
}
await mkdir(path.join(outputRoot, 'assets'));
for (const file of assets) {
  const destination = path.join(outputRoot, file);
  const asset = versionedAssets.get(file);
  if (asset) await writeFile(destination, asset.content);
  else await cp(path.join(root, file), destination);
}
await writeFile(path.join(outputRoot, '.nojekyll'), '');
await writeFile(path.join(outputRoot, 'course-build.json'), `${JSON.stringify({ subLessons: model.total, modules: model.modules.length })}\n`);
console.log(`Built ${pages.size} course pages and ${assets.length} assets in site/dist`);
