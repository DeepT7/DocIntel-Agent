const $ = (id) => document.getElementById(id);

/* ------------------------------------------------------------------ status */
let statusTimer;
function status(msg, isErr = false) {
  const el = $('status');
  el.textContent = msg;
  el.classList.toggle('err', isErr);
  el.classList.add('show');
  clearTimeout(statusTimer);
  statusTimer = setTimeout(() => el.classList.remove('show'), 2400);
}

/* --------------------------------------------------------------------- api */
async function api(url, { method = 'GET', body } = {}) {
  const opt = { method, headers: {} };
  if (body !== undefined) {
    opt.headers['Content-Type'] = 'application/json';
    opt.body = JSON.stringify(body);
  }
  const res = await fetch(url, opt);
  const raw = await res.text();
  let data = null;
  try { data = raw ? JSON.parse(raw) : null; } catch { data = raw; }
  if (!res.ok) throw new Error((data && data.detail) || res.statusText);
  return data;
}

// Shared wrapper: shows a spinner on the button while the task runs.
async function run(btn, okMsg, fn) {
  if (btn) { btn.classList.add('loading'); btn.disabled = true; }
  let ok = true;
  try {
    await fn();
    if (okMsg) status(okMsg);
  } catch (e) {
    ok = false;
    status(e.message || 'Request failed', true);
  } finally {
    if (btn) { btn.classList.remove('loading'); btn.disabled = false; }
  }
  return ok;
}

/* ------------------------------------------------------------ conversation */
// Each chat gets its own id, so messages/working-set/inherited scope never mix
// between conversations (or between two browser windows).
const CONV_KEY = 'docintel_conversation_id';
let conversationId = '';
try { conversationId = localStorage.getItem(CONV_KEY) || ''; } catch { conversationId = ''; }

// Per-user answer options, remembered across reloads. The composer chips read
// and write these, and every request carries the current value explicitly.
const PREF_EXTERNAL = 'docintel_external_search';
const PREF_THINKING = 'docintel_thinking';
const SOURCES_OPEN_KEY = 'docintel_sources_open';

function readPref(key) {
  try { return localStorage.getItem(key) === '1'; } catch { return false; }
}
function writePref(key, on) {
  try { localStorage.setItem(key, on ? '1' : '0'); } catch { /* private mode */ }
}

let allowExternal = readPref(PREF_EXTERNAL);
let thinkingMode = readPref(PREF_THINKING);
const pollingIndexJobs = new Set();

function storeConversation(id) {
  conversationId = id;
  try { localStorage.setItem(CONV_KEY, id); } catch { /* private mode */ }
}

function convQuery() {
  return '?conversation_id=' + encodeURIComponent(conversationId);
}

async function ensureConversation() {
  if (conversationId) return conversationId;
  const r = await api('/api/conversation/new', { method: 'POST', body: {} });
  storeConversation(r.conversation_id);
  return conversationId;
}

/* --------------------------------------------------------------- markdown */
function escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function inlineMd(s) {
  s = escapeHtml(s);
  s = s.replace(/`([^`]+)`/g, '<code class="inline">$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/__([^_]+)__/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  s = s.replace(/(^|[^_\w])_([^_\n]+)_/g, '$1<em>$2</em>');
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  return s;
}

// Self-contained Markdown -> HTML (escapes first, so it is XSS-safe).
function renderMarkdown(src) {
  if (!src) return '';
  const lines = String(src).replace(/\r\n?/g, '\n').split('\n');
  const out = [];
  const isBlockStart = (l) =>
    /^```/.test(l) || /^#{1,6}\s/.test(l) || /^>\s?/.test(l) ||
    /^\s*[-*+]\s+/.test(l) || /^\s*\d+[.)]\s+/.test(l) ||
    /^\s*([-*_])\1{2,}\s*$/.test(l);

  let i = 0;
  while (i < lines.length) {
    const line = lines[i];

    const fence = line.match(/^```(.*)$/);
    if (fence) {
      const lang = fence[1].trim();
      const buf = [];
      i++;
      while (i < lines.length && !/^```/.test(lines[i])) { buf.push(lines[i]); i++; }
      i++;
      out.push(`<pre class="code"><code${lang ? ` data-lang="${escapeHtml(lang)}"` : ''}>${escapeHtml(buf.join('\n'))}</code></pre>`);
      continue;
    }
    if (!line.trim()) { i++; continue; }

    const h = line.match(/^(#{1,6})\s+(.*)$/);
    if (h) { out.push(`<h${h[1].length}>${inlineMd(h[2])}</h${h[1].length}>`); i++; continue; }

    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) { out.push('<hr>'); i++; continue; }

    if (/^>\s?/.test(line)) {
      const buf = [];
      while (i < lines.length && /^>\s?/.test(lines[i])) { buf.push(lines[i].replace(/^>\s?/, '')); i++; }
      out.push(`<blockquote>${renderMarkdown(buf.join('\n'))}</blockquote>`);
      continue;
    }

    // table: header row + separator row
    if (line.includes('|') && i + 1 < lines.length &&
        lines[i + 1].includes('-') && /^\s*\|?[\s:|-]+\|[\s:|-]*$/.test(lines[i + 1])) {
      const cells = (l) => l.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
      const head = cells(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes('|')) { rows.push(cells(lines[i])); i++; }
      out.push(
        '<table><thead><tr>' + head.map((c) => `<th>${inlineMd(c)}</th>`).join('') + '</tr></thead><tbody>' +
        rows.map((r) => '<tr>' + r.map((c) => `<td>${inlineMd(c)}</td>`).join('') + '</tr>').join('') +
        '</tbody></table>'
      );
      continue;
    }

    if (/^\s*[-*+]\s+/.test(line)) {
      const buf = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) { buf.push(lines[i].replace(/^\s*[-*+]\s+/, '')); i++; }
      out.push('<ul>' + buf.map((x) => `<li>${inlineMd(x)}</li>`).join('') + '</ul>');
      continue;
    }

    if (/^\s*\d+[.)]\s+/.test(line)) {
      const buf = [];
      while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) { buf.push(lines[i].replace(/^\s*\d+[.)]\s+/, '')); i++; }
      out.push('<ol>' + buf.map((x) => `<li>${inlineMd(x)}</li>`).join('') + '</ol>');
      continue;
    }

    const buf = [line];
    i++;
    while (i < lines.length && lines[i].trim() && !isBlockStart(lines[i])) { buf.push(lines[i]); i++; }
    out.push(`<p>${inlineMd(buf.join('\n')).replace(/\n/g, '<br>')}</p>`);
  }
  return out.join('\n');
}

/* ------------------------------------------------------------ shared bits */
function sourcesHtml(sources, externalSources = []) {
  const blocks = [];
  const local = (sources || []).map((s, i) => {
    const label = s.title || s.path || 'source';
    const page = typeof s.page === 'number' && s.page > 0 ? ` · p. ${s.page}` : '';
    const sectionLabel = s.section_title_clean || s.section_heading;
    const sec = sectionLabel ? ' · ' + sectionLabel : '';
    const score = typeof s.score === 'number' ? ` · ${s.score.toFixed(3)}` : '';
    return `<span class="src"><b>[${i + 1}]</b> ${escapeHtml(label)}${page}${escapeHtml(sec)}${score}</span>`;
  }).join('');
  if (local) {
    blocks.push(`<div class="muted" style="margin-bottom:4px">Sources</div>${local}`);
  }
  // Web results have no local path/score: show the title linked to the URL so
  // the citation in the answer can be verified.
  const web = (externalSources || []).map((s) => {
    const title = s.title || s.url || 'web result';
    const href = s.url ? ` href="${escapeHtml(s.url)}"` : '';
    const snippet = s.snippet
      ? `<div class="muted">${escapeHtml(s.snippet.slice(0, 160))}</div>`
      : '';
    return `<div class="src web"><a${href} target="_blank" rel="noopener noreferrer">${escapeHtml(title)}</a>${snippet}</div>`;
  }).join('');
  if (web) {
    blocks.push(`<div class="muted" style="margin:6px 0 4px">Web sources</div>${web}`);
  }
  if (!blocks.length) return '';
  const count = (sources || []).length + (externalSources || []).length;
  return `<details class="sources"><summary>Sources (${count})</summary><div class="sources-body">${blocks.join('')}</div></details>`;
}

/* -------------------------------------------------------------------- chat */
function scrollDown() {
  const m = $('messages');
  m.scrollTop = m.scrollHeight;
}

function clearEmpty() {
  const e = $('msglist').querySelector('.empty');
  if (e) e.remove();
}

function showEmpty() {
  $('msglist').innerHTML =
    '<div class="empty"><h2>Ask your documents</h2>' +
    '<p>Pick a folder on the left, update the index, then ask anything.</p></div>';
}

function addUser(text) {
  clearEmpty();
  const el = document.createElement('div');
  el.className = 'msg user';
  const b = document.createElement('div');
  b.className = 'bubble';
  b.textContent = text;
  el.appendChild(b);
  $('msglist').appendChild(el);
  scrollDown();
  return el;
}

function addBot(text, thinking = false, sources = [], externalSources = []) {
  clearEmpty();
  const el = document.createElement('div');
  el.className = 'msg bot';
  const av = document.createElement('div');
  av.className = 'avatar';
  av.textContent = 'AI';
  const c = document.createElement('div');
  c.className = 'content md' + (thinking ? ' thinking' : '');
  if (thinking) c.textContent = text;
  else c.innerHTML = renderMarkdown(text) + sourcesHtml(sources, externalSources);
  el.append(av, c);
  $('msglist').appendChild(el);
  scrollDown();
  return el;
}

function autoGrow(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 200) + 'px';
}

/**
 * POST and read a Server-Sent Events response.
 * EventSource cannot send a JSON body, so the stream is parsed by hand. One
 * frame = optional `event:` line(s) plus `data:` lines; comments (": ...")
 * are heartbeats and are skipped.
 */
async function streamAsk(body, onEvent) {
  const res = await fetch('/api/ask/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const raw = await res.text();
    let data = null;
    try { data = raw ? JSON.parse(raw) : null; } catch { data = raw; }
    throw new Error((data && data.detail) || res.statusText);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  const flush = (block) => {
    let event = 'message';
    const data = [];
    for (const line of block.split('\n')) {
      if (!line || line.startsWith(':')) continue;
      if (line.startsWith('event:')) event = line.slice(6).trim();
      else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
    }
    if (!data.length) return;
    let payload = {};
    try { payload = JSON.parse(data.join('\n')); } catch { payload = {}; }
    onEvent(event, payload);
  };
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf('\n\n')) >= 0) {
      const block = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      flush(block);
    }
  }
  buf += decoder.decode();
  if (buf.trim()) flush(buf);
}

async function send(btn) {
  const input = $('aq');
  const query = input.value.trim();
  if (!query) return;
  addUser(query);
  input.value = '';
  autoGrow(input);

  const thinking = addBot('Processing…', true);
  const statusEl = thinking.querySelector('.content');
  if (btn) { btn.classList.add('loading'); btn.disabled = true; }
  try {
    await ensureConversation();
    // The server owns the selection (excluded_docs); the flag tells it to apply it.
    // The two answer options are explicit per request, so the user can change
    // them from message to message without touching any stored state.
    const body = {
      query,
      use_selection: true,
      conversation_id: conversationId,
      allow_external: allowExternal,
      thinking: thinkingMode,
    };
    let result = null;
    let streamError = null;
    await streamAsk(body, (event, data) => {
      if (event === 'status' && data.message) {
        statusEl.textContent = data.message;
        scrollDown();
      } else if (event === 'done') {
        result = data;
      } else if (event === 'error') {
        streamError = data.message || 'request failed';
      }
    });
    thinking.remove();
    if (result) {
      addBot(result.answer || '(no answer)', false, result.sources || [], result.external_sources || []);
      if (result.working_set) renderWorkingSet(result.working_set);
      status('Answer ready');
    } else {
      addBot('Error: ' + (streamError || 'stream ended before the answer'), false, []);
      status(streamError || 'request failed', true);
    }
  } catch (e) {
    thinking.remove();
    addBot('Error: ' + (e.message || 'request failed'), false, []);
    status(e.message, true);
  } finally {
    if (btn) { btn.classList.remove('loading'); btn.disabled = false; }
    input.focus();
  }
}

async function loadSession() {
  try {
    const s = await api('/api/session' + convQuery());
    if (Array.isArray(s) && s.length) {
      $('msglist').innerHTML = '';
      s.forEach((m) => (m.role === 'user' ? addUser(m.content) : addBot(m.content, false, [])));
    } else {
      showEmpty();
    }
  } catch {
    showEmpty();
  }
}

/* ------------------------------------------------------------ working set */
let workingSet = [];

function baseName(p) {
  return String(p || '').split('/').filter(Boolean).pop() || p;
}

function renderWorkingSet(docs) {
  workingSet = Array.isArray(docs) ? docs : [];
  const el = $('workingset');
  el.innerHTML = workingSet.map((p) =>
    `<span class="chip" title="${escapeHtml(p)}">` +
      `<span class="chip-label">${escapeHtml(baseName(p))}</span>` +
      `<button class="chip-x" data-path="${escapeHtml(p)}" aria-label="Unpin">×</button>` +
    `</span>`
  ).join('');
}

async function unpin(path) {
  const remaining = workingSet.filter((p) => p !== path);
  try {
    const r = await api('/api/working-set', {
      method: 'POST',
      body: { paths: remaining, conversation_id: conversationId },
    });
    renderWorkingSet(r.active_docs || remaining);
    status('Unpinned ' + baseName(path));
  } catch (e) {
    status(e.message, true);
  }
}

/* -------------------------------------------------------- source toggles */
// Explicit selection: unchecked files are removed from the query scope. This
// beats guessing from the message text — the user's choice is authoritative.
let allSources = [];
let excludedSet = new Set();

function setSourcesOpen(open) {
  $('sourcesBody').hidden = !open;
  $('btnToggleSrc').textContent = open ? '▾' : '▸';
  $('btnToggleSrc').setAttribute('aria-expanded', String(open));
  $('btnToggleSrc').title = open ? 'Collapse file list' : 'Expand file list';
  try { localStorage.setItem(SOURCES_OPEN_KEY, open ? '1' : '0'); } catch { /* private mode */ }
}

function renderSources() {
  const el = $('sources');
  if (!allSources.length) {
    el.innerHTML = '<div class="muted">No indexed files. Pick a folder and Update index.</div>';
    updateSourceHint();
    return;
  }
  el.innerHTML = allSources.map((p) => {
    const on = !excludedSet.has(p);
    return '<label class="src-item">' +
      '<input type="checkbox" data-path="' + escapeHtml(p) + '"' + (on ? ' checked' : '') + '>' +
      '<span class="src-name" title="' + escapeHtml(p) + '">' + escapeHtml(baseName(p)) + '</span>' +
      '</label>';
  }).join('');
  updateSourceHint();
}

function renderFailures(failures) {
  const el = $('failures');
  if (!el) return;
  const list = failures || [];
  if (!list.length) { el.innerHTML = ''; return; }
  el.innerHTML =
    '<div class="failures-head">' + list.length +
    (list.length === 1 ? ' file could not be indexed' : ' files could not be indexed') +
    '</div>' +
    list.map((f) =>
      '<div class="fail-item">' +
        '<span class="fail-name" title="' + escapeHtml(f.rel_path) + '">' +
          escapeHtml(baseName(f.rel_path)) + '</span>' +
        '<span class="fail-msg">' + escapeHtml(f.error || 'unknown error') + '</span>' +
      '</div>'
    ).join('');
}

async function loadFailures() {
  try {
    renderFailures(await api('/api/index/failures'));
  } catch {
    renderFailures([]);
  }
}

function updateSourceHint() {
  const total = allSources.length;
  const active = total - excludedSet.size;
  if (!total) {
    $('srcHint').textContent = '';
    return;
  }
  $('srcHint').textContent = active === 0
    ? `0/${total} selected · No-Context mode`
    : `${active}/${total} selected`;
}

async function loadSources() {
  try {
    const list = await api('/api/sources');
    allSources = (list || []).map((s) => s.path).filter(Boolean);
  } catch {
    allSources = [];
  }
  // Drop stale selections that no longer exist in the folder.
  excludedSet = new Set([...excludedSet].filter((p) => allSources.includes(p)));
  renderSources();
  await loadFailures();
}

async function saveSelection() {
  try {
    await api('/api/selection', { method: 'POST', body: { paths: [...excludedSet] } });
  } catch (e) {
    status(e.message, true);
  }
}

function onSourceToggle(e) {
  const cb = e.target.closest('input[type="checkbox"]');
  if (!cb || !cb.dataset.path) return;
  if (cb.checked) excludedSet.delete(cb.dataset.path);
  else excludedSet.add(cb.dataset.path);
  updateSourceHint();
  saveSelection();
}

async function setAllSources(all) {
  excludedSet = all ? new Set() : new Set(allSources);
  renderSources();
  await saveSelection();
}

/* ------------------------------------------------------------ side tools */
async function loadState() {
  const s = await api('/api/state' + convQuery());
  $('state').textContent = 'scope: ' + (s.scope || '(none)');
  renderWorkingSet(s.active_docs || []);
  excludedSet = new Set(s.excluded_docs || []);
}

async function useFolder(path, btn) {
  path = (path || '').trim();
  if (!path) { status('Select a folder', true); return false; }
  return run(btn, 'Folder selected', async () => {
    try {
      await api('/api/scope', {
        method: 'POST',
        body: { path, conversation_id: conversationId },
      });
    } catch (e) {
      // Keep the error visible (the status toast disappears quickly).
      $('state').textContent = e.message || 'Folder not found';
      throw e;
    }
    // A new folder starts a fresh context for this conversation.
    $('msglist').innerHTML = '';
    renderWorkingSet([]);
    showEmpty();
    await loadState();
    await loadSources();
    await loadSession();
  });
}

async function syncIndex(btn) {
  return run(btn, 'Indexing started', async () => {
    const r = await api('/api/sync', { method: 'POST', body: {} });
    if (!r || !r.job_id) { await loadSources(); return; }
    pollIndexJob(r.job_id);
  });
}

/* --------------------------------------------------------------- settings */
function formatRelative(ts) {
  if (!ts) return 'never used';
  const days = Math.floor((Date.now() / 1000 - ts) / 86400);
  if (days <= 0) return 'used today';
  if (days === 1) return 'used yesterday';
  if (days < 30) return `used ${days} days ago`;
  return `used ${Math.floor(days / 30)} months ago`;
}

function renderFolders(folders) {
  const box = $('folderList');
  if (!folders || !folders.length) {
    box.textContent = 'No indexed folders.';
    return;
  }
  box.innerHTML = '';
  for (const f of folders) {
    const row = document.createElement('div');
    row.className = 'folder-row';
    const name = document.createElement('div');
    name.className = 'folder-name';
    name.textContent = f.scope;
    const meta = document.createElement('div');
    meta.className = 'folder-meta';
    meta.textContent = `${f.files} files · ${formatRelative(f.last_used)}`;
    const btn = document.createElement('button');
    btn.className = 'ghost danger small';
    btn.textContent = 'Clean';
    btn.dataset.scope = f.scope;
    row.append(name, meta, btn);
    box.appendChild(row);
  }
}

function syncAutoCleanHint(days) {
  const hint = $('autoCleanHint');
  hint.textContent = days > 0
    ? `Folders not opened for ${days} days are cleaned automatically when the app starts.`
    : 'Indexes are kept until you clean them here.';
}

async function loadSettings() {
  const s = await api('/api/settings');
  const days = s.auto_clean_days || 0;
  const select = $('autoCleanDays');
  if (![...select.options].some((o) => Number(o.value) === days)) {
    const opt = document.createElement('option');
    opt.value = String(s.ttl_days || days);
    opt.textContent = `${s.ttl_days || days} days`;
    select.appendChild(opt);
  }
  select.value = String(days);
  syncAutoCleanHint(days);
  renderFolders(s.folders);
}

async function openSettings() {
  $('settingsModal').hidden = false;
  try { await loadSettings(); } catch (e) { status(e.message, true); }
}

function closeSettings() {
  $('settingsModal').hidden = true;
}

async function setAutoClean(days) {
  try {
    await api('/api/settings', { method: 'POST', body: { auto_clean_days: Number(days) } });
    syncAutoCleanHint(Number(days));
  } catch (e) { status(e.message, true); }
}

async function cleanScope(scope, btn) {
  if (!confirm(`Remove the search index for this folder?\n\n${scope}\n\nThe files on disk are not touched.`)) return;
  return run(btn, 'Index cleaned', async () => {
    await api('/api/prune?scope=' + encodeURIComponent(scope), { method: 'POST' });
    await loadSettings();
    await loadSources();
  });
}

async function cleanAll(btn) {
  if (!confirm('Remove the search index for ALL indexed folders?\n\nThe files on disk are not touched.')) return;
  return run(btn, 'All indexes cleaned', async () => {
    const s = await api('/api/settings');
    for (const f of s.folders) {
      await api('/api/prune?scope=' + encodeURIComponent(f.scope), { method: 'POST' });
    }
    await loadSettings();
    await loadSources();
  });
}
async function waitForJob(jobId) {
  for (;;) {
    await new Promise((resolve) => setTimeout(resolve, 1000));
    const job = await api('/api/job/' + jobId).catch(() => null);
    if (!job || job.status === 'done' || job.status === 'error') return job;
  }
}

// Indexing runs server-side; the UI stays responsive and refreshes Sources when
// the job finishes instead of waiting for embeddings.
async function pollIndexJob(jobId) {
  if (pollingIndexJobs.has(jobId)) return;
  pollingIndexJobs.add(jobId);
  $('state').textContent = 'Indexing…';
  try {
    const job = await waitForJob(jobId);
    if (!job || job.status === 'error') {
      status((job && job.error) || 'Index failed', true);
      $('state').textContent = '';
      return;
    }
    await loadSources();
    const failed = job.result && job.result.failed ? Object.keys(job.result.failed).length : 0;
    if (failed) {
      $('state').textContent = 'Index updated · ' + failed +
        (failed === 1 ? ' file skipped' : ' files skipped') + ' (see Sources)';
      status(failed + (failed === 1 ? ' file could not be indexed' : ' files could not be indexed'), true);
    } else {
      $('state').textContent = 'Index updated';
    }
  } finally {
    pollingIndexJobs.delete(jobId);
  }
}

// The server opens the OS folder dialog (the browser cannot expose absolute
// paths). Picking a folder immediately selects and indexes it.
async function browseFolder(btn) {
  return run(btn, '', async () => {
    $('state').textContent = 'Select a folder in the dialog…';
    let r;
    try {
      r = await api('/api/pick-folder', { method: 'POST', body: {} });
    } finally {
      $('state').textContent = '';
    }
    if (!r || !r.path) return;
    if (await useFolder(r.path, null)) await syncIndex($('btnSync'));
  });
}

/* --------------------------------------------------------------- wiring */
function enableRipple(root) {
  root.addEventListener('click', (e) => {
    const btn = e.target.closest('button');
    if (!btn || btn.disabled || btn.classList.contains('chip-x')) return;
    const rect = btn.getBoundingClientRect();
    const size = Math.max(rect.width, rect.height);
    const span = document.createElement('span');
    span.className = 'ripple';
    span.style.width = span.style.height = `${size}px`;
    span.style.left = `${e.clientX - rect.left - size / 2}px`;
    span.style.top = `${e.clientY - rect.top - size / 2}px`;
    btn.appendChild(span);
    setTimeout(() => span.remove(), 520);
  });
}

document.addEventListener('DOMContentLoaded', () => {
  const btnSync = $('btnSync');
  const btnAsk = $('btnAsk');
  const aq = $('aq');

  // Gemini-style mode chips: two visible toggles that stay in sync with the
  // saved preference. No popup, so there is nothing to open/close incorrectly.
  const bindModeChip = (id, get, set) => {
    const btn = $(id);
    if (!btn) return;
    const render = () => {
      const on = get();
      btn.setAttribute('aria-pressed', String(on));
      btn.classList.toggle('on', on);
    };
    render();
    btn.addEventListener('click', () => {
      set(!get());
      render();
    });
  };
  bindModeChip(
    'btnExternal',
    () => allowExternal,
    (on) => { allowExternal = on; writePref(PREF_EXTERNAL, on); },
  );
  bindModeChip(
    'btnThinking',
    () => thinkingMode,
    (on) => { thinkingMode = on; writePref(PREF_THINKING, on); },
  );

  $('composer').addEventListener('submit', (e) => { e.preventDefault(); send(btnAsk); });
  aq.addEventListener('input', () => autoGrow(aq));
  aq.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(btnAsk); }
  });

  btnSync.addEventListener('click', () => syncIndex(btnSync));
  $('btnSettings').addEventListener('click', openSettings);
  $('settingsModal').addEventListener('click', (e) => {
    if (e.target.closest('[data-close]')) { closeSettings(); return; }
    const btn = e.target.closest('button[data-scope]');
    if (btn) cleanScope(btn.dataset.scope, btn);
  });
  $('autoCleanDays').addEventListener('change', (e) => setAutoClean(e.target.value));
  $('btnCleanAll').addEventListener('click', (e) => cleanAll(e.currentTarget));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !$('settingsModal').hidden) closeSettings();
  });
  $('btnClear').addEventListener('click', (e) => run(e.currentTarget, 'New chat', async () => {
    const r = await api('/api/conversation/new', { method: 'POST', body: {} });
    storeConversation(r.conversation_id);
    $('msglist').innerHTML = '';
    renderWorkingSet([]);
    showEmpty();
    await loadState();
  }));

  $('workingset').addEventListener('click', (e) => {
    const btn = e.target.closest('.chip-x');
    if (btn) unpin(btn.dataset.path);
  });

  $('sources').addEventListener('change', onSourceToggle);
  $('btnAllSrc').addEventListener('click', (e) => run(e.currentTarget, 'All sources on', () => setAllSources(true)));
  $('btnNoneSrc').addEventListener('click', (e) => run(e.currentTarget, 'No sources selected', () => setAllSources(false)));

  let sourcesOpen = true;
  try { sourcesOpen = localStorage.getItem(SOURCES_OPEN_KEY) !== '0'; } catch { /* private mode */ }
  setSourcesOpen(sourcesOpen);
  $('sourcesTool').querySelector('.tool-head').addEventListener('click', () => {
    setSourcesOpen($('sourcesBody').hidden);
  });

  $('btnBrowse').addEventListener('click', (e) => browseFolder(e.currentTarget));

  enableRipple(document);
  (async () => {
    try {
      await ensureConversation();
      await loadState();
      await loadSources();
      await loadSession();
    } catch (e) {
      status(e.message, true);
    }
  })();
});
