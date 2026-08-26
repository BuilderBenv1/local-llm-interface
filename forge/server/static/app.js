const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g,
  (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const S = {
  workflows: [], runs: [], models: [],
  workflow: null, run: null, active: false,
  nodes: new Map(),          // id -> {el, streamEl, callsEl, textNode}
  started: 0, tokensIn: 0, tokensOut: 0, ctx: 16384,
  es: null, timer: null,
};

const api = async (path, opts) => {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let m = r.statusText;
    try { m = (await r.json()).detail || m; } catch { /* keep */ }
    throw new Error(m);
  }
  return r.json();
};

// ─── status ────────────────────────────────────────────────────────────────
async function loadStatus() {
  try {
    const s = await api('/api/status');
    if (!s.ready) {
      $('dot').className = 'dot bad';
      $('statusTx').textContent = 'offline';
      $('runBtn').disabled = true;
      return;
    }
    $('dot').className = 'dot ok';
    $('statusTx').textContent = 'ready';
    $('runBtn').disabled = false;
    S.models = s.models;
    $('mdSel').innerHTML = s.models.map((m) => {
      const short = m.name.includes('/') ? m.name.split('/').pop() : m.name;
      return `<option value="${esc(m.name)}">${esc(short)}</option>`;
    }).join('');
    // A mid-size instruct model is usually the better agent driver locally:
    // the biggest model is slower by more than it is better.
    const pref = s.models.findIndex((m) => /qwen3.*(8b|9b|7b)/i.test(m.name));
    if (pref >= 0) $('mdSel').selectedIndex = pref;
  } catch {
    $('dot').className = 'dot bad';
    $('statusTx').textContent = 'offline';
  }
}

// ─── workflows ─────────────────────────────────────────────────────────────
async function loadWorkflows() {
  S.workflows = await api('/api/workflows');
  $('wfSel').innerHTML = S.workflows.map((w) =>
    `<option value="${esc(w.id)}">${esc(w.name)}</option>`).join('');
  $('wfList').innerHTML = S.workflows.map((w) => `
    <button class="item ${w.ok ? '' : 'bad'}" data-wf="${esc(w.id)}"
            aria-current="${w.id === S.workflow}">
      ${esc(w.name)}
      <span class="sub">${w.ok ? `${w.nodes} nodes` : 'has a problem'}</span>
    </button>`).join('');
  document.querySelectorAll('[data-wf]').forEach((el) => {
    el.onclick = () => selectWorkflow(el.dataset.wf);
  });
  if (!S.workflow && S.workflows.length) selectWorkflow(S.workflows[0].id);
}

async function selectWorkflow(id) {
  S.workflow = id;
  $('wfSel').value = id;
  document.querySelectorAll('[data-wf]').forEach((el) =>
    el.setAttribute('aria-current', String(el.dataset.wf === id)));
  const wf = await api(`/api/workflows/${id}`);
  $('src').value = wf.source;
  $('saveBtn').hidden = false;
  $('sideMsg').className = 'msg' + (wf.ok ? '' : ' bad');
  $('sideMsg').textContent = wf.ok ? '' : wf.error;
}

// ─── runs list ─────────────────────────────────────────────────────────────
async function loadRuns() {
  S.runs = await api('/api/runs');
  $('runList').innerHTML = S.runs.map((r) => `
    <button class="item" data-run="${esc(r.id)}" aria-current="${r.id === S.run}">
      <span class="st ${esc(r.status)}"></span>${esc(r.workflow)}
      <span class="sub">${esc(r.id)}</span>
    </button>`).join('');
  document.querySelectorAll('[data-run]').forEach((el) => {
    el.onclick = () => openRun(el.dataset.run);
  });
}

// ─── running ───────────────────────────────────────────────────────────────
$('runBtn').onclick = async () => {
  const wf = S.workflows.find((w) => w.id === $('wfSel').value);
  if (!wf) return;
  if (!wf.ok) { $('sideMsg').className = 'msg bad'; $('sideMsg').textContent = wf.error; return; }
  const names = Object.keys(wf.inputs || {});
  if (!names.length) return startRun(wf.id, {});

  $('dlgTitle').textContent = wf.name;
  $('dlgFields').innerHTML = names.map((n) => `
    <div class="f"><label for="in-${esc(n)}">${esc(n)}</label>
    <input id="in-${esc(n)}" placeholder="${esc(wf.inputs[n])}"></div>`).join('');
  const dlg = $('inputsDlg');
  dlg.showModal();
  setTimeout(() => dlg.querySelector('input')?.focus(), 30);
  dlg.onclose = () => {
    if (dlg.returnValue !== 'go') return;
    const inputs = {};
    names.forEach((n) => { inputs[n] = $(`in-${n}`).value.trim(); });
    startRun(wf.id, inputs);
  };
};

async function startRun(workflow, inputs) {
  try {
    const r = await api('/api/runs', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workflow, inputs, model: $('mdSel').value, context: S.ctx }),
    });
    await loadRuns();
    openRun(r.id);
  } catch (e) {
    $('sideMsg').className = 'msg bad';
    $('sideMsg').textContent = e.message;
  }
}

$('stopBtn').onclick = () => S.run && api(`/api/runs/${S.run}/stop`, { method: 'POST' });

function openRun(id) {
  if (S.es) { S.es.close(); S.es = null; }
  clearInterval(S.timer);
  S.run = id;
  S.nodes.clear();
  S.tokensIn = S.tokensOut = 0;
  S.started = Date.now();
  document.querySelectorAll('[data-run]').forEach((el) =>
    el.setAttribute('aria-current', String(el.dataset.run === id)));
  $('main').innerHTML = '';
  $('barRun').textContent = id;
  setBar();

  S.es = new EventSource(`/api/runs/${id}/events`);
  S.es.onmessage = (m) => { try { handle(JSON.parse(m.data)); } catch { /* skip */ } };
  S.es.addEventListener('closed', () => { S.es.close(); S.es = null; setActive(false); });
  S.es.onerror = () => { if (S.es) { S.es.close(); S.es = null; } setActive(false); };
  S.timer = setInterval(setBar, 500);
  loadFiles();
}

function setActive(on) {
  S.active = on;
  $('runBtn').hidden = on;
  $('stopBtn').hidden = !on;
  if (!on) { $('barNode').textContent = ''; loadFiles(); loadRuns(); }
}

function setBar() {
  $('barIn').textContent = S.tokensIn.toLocaleString();
  $('barOut').textContent = S.tokensOut.toLocaleString();
  if (S.started) {
    const s = Math.round((Date.now() - S.started) / 1000);
    $('barTime').textContent = s > 90 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${s}s`;
  }
  const pct = Math.min(100, (S.tokensIn / S.ctx) * 100);
  $('gauge').style.width = `${pct}%`;
}

// ─── event handling ────────────────────────────────────────────────────────
function handle(ev) {
  const d = ev.data || {};
  switch (ev.kind) {
    case 'run.start': {
      setActive(true);
      S.started = ev.ts * 1000;
      const wf = S.workflows.find((w) => w.id === S.workflow);
      $('main').innerHTML =
        `<div class="head"><h1>${esc(d.workflow)}</h1><span class="id">${esc(S.run)}</span></div>
         <p class="desc">${esc(wf?.description || '')}</p><div id="nodes"></div>`;
      d.nodes.forEach(addNode);
      break;
    }
    case 'node.start': {
      const n = S.nodes.get(d.id); if (!n) break;
      n.el.dataset.status = 'running';
      n.el.querySelector('.g').textContent = '◐';
      n.body.hidden = false;
      $('barNode').textContent = `▸ ${d.title || d.id}`;
      n.el.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      break;
    }
    case 'node.text': {
      const n = S.nodes.get(d.id); if (!n) break;
      n.textNode.appendData(d.t);       // append to one text node, no reflow churn
      n.stream.scrollTop = n.stream.scrollHeight;
      break;
    }
    case 'tool.start': {
      const n = S.nodes.get(d.id); if (!n) break;
      const args = Object.entries(d.args || {})
        .map(([k, v]) => `${k}=${String(v).slice(0, 48)}`).join(' ');
      const row = document.createElement('div');
      row.className = 'call';
      row.innerHTML = `<span class="n">${esc(d.tool)}</span>
        <span class="a">${esc(args)}</span><span class="r">…</span>`;
      n.calls.appendChild(row);
      n.pending = row;
      break;
    }
    case 'tool.done': {
      const n = S.nodes.get(d.id); if (!n || !n.pending) break;
      n.pending.classList.add(d.ok ? 'ok' : 'no');
      n.pending.querySelector('.r').textContent = d.ok ? 'ok' : 'failed';
      if (!d.ok && d.error) n.pending.querySelector('.a').textContent = d.error.slice(0, 90);
      n.pending = null;
      break;
    }
    case 'node.nudge': {
      const n = S.nodes.get(d.id); if (!n) break;
      const w = document.createElement('div');
      w.className = 'warn';
      w.textContent = 'Said it would act but did not — nudged once.';
      n.body.appendChild(w);
      break;
    }
    case 'node.warning': {
      const n = S.nodes.get(d.id); if (!n) break;
      const w = document.createElement('div');
      w.className = 'warn'; w.textContent = d.message;
      n.body.appendChild(w);
      break;
    }
    case 'node.end': {
      const n = S.nodes.get(d.id); if (!n) break;
      n.el.dataset.status = d.status;
      n.el.querySelector('.g').textContent =
        { done: '✓', failed: '✕', skipped: '⊘' }[d.status] || '○';
      if (d.seconds != null) n.el.querySelector('.meta').textContent = `${d.seconds}s`;
      if (d.status === 'failed' && d.error) {
        const e = document.createElement('div');
        e.className = 'err'; e.textContent = d.error;
        n.body.appendChild(e);
      }
      if (d.status === 'done' && !n.stream.textContent.trim() && !n.calls.children.length) {
        n.body.hidden = true;
      }
      loadFiles();
      break;
    }
    case 'run.end':
      setActive(false);
      S.tokensIn = d.tokens_in ?? S.tokensIn;
      S.tokensOut = d.tokens_out ?? S.tokensOut;
      setBar();
      break;
    case 'run.error': {
      const e = document.createElement('div');
      e.className = 'err'; e.textContent = d.message;
      $('main').appendChild(e);
      break;
    }
    default: break;
  }
  // The runner reports totals only at the end, so approximate as we go.
  if (ev.kind === 'node.text') S.tokensOut += Math.max(1, Math.round(d.t.length / 3.6));
  if (ev.kind === 'node.start') S.tokensIn += 0;
}

function addNode(n) {
  const el = document.createElement('div');
  el.className = 'node';
  el.dataset.status = 'pending';
  el.innerHTML = `
    <div class="node-h">
      <span class="g">○</span>
      <span class="kind">${esc(n.kind)}</span>
      <span class="t">${esc(n.title || n.id)}</span>
      <span class="meta"></span>
    </div>
    <div class="node-b" hidden><div class="stream"></div><div class="calls"></div></div>`;
  const body = el.querySelector('.node-b');
  el.querySelector('.node-h').onclick = () => { body.hidden = !body.hidden; };
  $('nodes').appendChild(el);
  const stream = el.querySelector('.stream');
  const textNode = document.createTextNode('');
  stream.appendChild(textNode);
  S.nodes.set(n.id, { el, body, stream, textNode, calls: el.querySelector('.calls'),
                      pending: null });
}

// ─── side panel ────────────────────────────────────────────────────────────
document.querySelectorAll('.tab').forEach((t) => {
  t.onclick = () => {
    document.querySelectorAll('.tab').forEach((x) =>
      x.setAttribute('aria-selected', String(x === t)));
    $('pane-files').hidden = t.dataset.pane !== 'files';
    $('pane-source').hidden = t.dataset.pane !== 'source';
  };
});

async function loadFiles() {
  if (!S.run) return;
  try {
    const files = await api(`/api/runs/${S.run}/files`);
    $('pane-files').innerHTML = files.length
      ? files.map((f) => `<div class="file" data-file="${esc(f.path)}">
           <span>${esc(f.path)}</span><span class="b">${f.bytes}</span></div>`).join('')
      : '<p class="msg">No files yet.</p>';
    document.querySelectorAll('[data-file]').forEach((el) => {
      el.onclick = async () => {
        const r = await api(`/api/runs/${S.run}/file?path=${encodeURIComponent(el.dataset.file)}`);
        $('pane-files').innerHTML =
          `<div class="file" id="backBtn"><span>← back</span></div>
           <pre class="code">${esc(r.content)}</pre>`;
        $('backBtn').onclick = loadFiles;
      };
    });
  } catch { /* run may not have a workspace yet */ }
}

$('saveBtn').onclick = async () => {
  const r = await api(`/api/workflows/${S.workflow}`, {
    method: 'PUT', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ source: $('src').value }),
  });
  $('sideMsg').className = 'msg ' + (r.ok ? 'ok' : 'bad');
  $('sideMsg').textContent = r.ok ? 'Saved.' : r.error;
  if (r.ok) await loadWorkflows();
};

$('wfSel').onchange = () => selectWorkflow($('wfSel').value);

document.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && !S.active) $('runBtn').click();
  if (e.key === '.' && e.ctrlKey && S.active) $('stopBtn').click();
});

(async function start() {
  await loadStatus();
  await loadWorkflows();
  await loadRuns();
  setInterval(loadStatus, 30000);
})();
