const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g,
  (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const S = {
  workflows: [], runs: [], models: [], templates: [], agents: [], usage: {},
  workflow: null, run: null, active: false, lastInputs: {},
  nodes: new Map(), order: [],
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
const json = (body) => ({
  method: 'POST', headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});

// ─── status ────────────────────────────────────────────────────────────────
async function loadStatus() {
  try {
    const s = await api('/api/status');
    if (!s.ready) {
      $('dot').className = 'dot bad'; $('statusTx').textContent = 'offline';
      $('runBtn').disabled = true; return;
    }
    $('dot').className = 'dot ok'; $('statusTx').textContent = 'ready';
    $('runBtn').disabled = false;
    S.models = s.models;
    $('mdSel').innerHTML = s.models.map((m) => {
      const short = m.name.includes('/') ? m.name.split('/').pop() : m.name;
      return `<option value="${esc(m.name)}">${esc(short)}</option>`;
    }).join('');
    // Mid-size instruct models drive agents better locally than the biggest
    // one: the big model is slower by more than it is better.
    const pref = s.models.findIndex((m) => /qwen3.*(8b|9b|7b)|ornith/i.test(m.name));
    if (pref >= 0) $('mdSel').selectedIndex = pref;
  } catch {
    $('dot').className = 'dot bad'; $('statusTx').textContent = 'offline';
  }
}

// ─── workflows ─────────────────────────────────────────────────────────────
async function loadWorkflows() {
  [S.workflows, S.usage] = await Promise.all([
    api('/api/workflows'), api('/api/usage').catch(() => ({})),
  ]);
  $('wfSel').innerHTML = S.workflows.map((w) =>
    `<option value="${esc(w.id)}">${esc(w.name)}</option>`).join('');
  $('wfList').innerHTML = S.workflows.map((w) => {
    const n = S.usage[w.id]?.count || 0;
    return `<button class="item ${w.ok ? '' : 'bad'}" data-wf="${esc(w.id)}"
              aria-current="${w.id === S.workflow}">${esc(w.name)}
              ${n ? `<span class="tag">${n}×</span>` : ''}
              <span class="sub">${w.ok ? `${w.nodes} nodes` : 'broken'}</span></button>`;
  }).join('');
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
  if (!S.run) showIdle();
}

// ─── idle screen: templates gallery ────────────────────────────────────────
async function showIdle() {
  if (!S.templates.length) S.templates = await api('/api/templates').catch(() => []);
  const suggestion = S.workflow
    ? await api(`/api/suggestion/${S.workflow}`).catch(() => ({})) : {};
  const tip = suggestion.workflow ? `
    <div class="tip">
      <span class="x">You have run this ${suggestion.times} times with the same
        inputs.<br><span class="why">Save them as a preset and it is one click
        next time.</span></span>
      <button class="btn btn-sm btn-go" id="tipSave">Save preset</button>
    </div>` : '';

  $('main').innerHTML = `${tip}
    <div class="empty">
      <h2>Nothing running</h2>
      <p>Pick a workflow and press <code>Run</code>, or start from a template.</p>
    </div>
    <span class="sign" style="display:block;margin-bottom:2px">Templates</span>
    <div class="cards">${S.templates.map((t) => `
      <div class="card" data-tpl="${esc(t.id)}">
        <h3>${esc(t.name)}</h3><p>${esc(t.description)}</p>
        <div class="f"><span class="kind">${esc(t.category)}</span>
        <span class="meta">${t.nodes} nodes</span></div>
      </div>`).join('')}</div>`;

  document.querySelectorAll('[data-tpl]').forEach((el) => {
    el.onclick = async () => {
      const r = await api('/api/workflows/from-template', json({ template: el.dataset.tpl }));
      await loadWorkflows();
      selectWorkflow(r.id);
      document.querySelector('[data-pane=source]').click();
    };
  });
  if (suggestion.workflow) {
    $('tipSave').onclick = () => openPresetDialog(suggestion.inputs, suggestion.model);
  }
}

$('newBtn').onclick = showIdle;

// ─── runs ──────────────────────────────────────────────────────────────────
async function loadRuns() {
  S.runs = await api('/api/runs');
  $('runList').innerHTML = S.runs.slice(0, 20).map((r) => `
    <button class="item" data-run="${esc(r.id)}" aria-current="${r.id === S.run}">
      <span class="st ${esc(r.status)}"></span>${esc(r.workflow)}
      <span class="sub">${esc(r.id)}</span></button>`).join('');
  document.querySelectorAll('[data-run]').forEach((el) => {
    el.onclick = () => openRun(el.dataset.run);
  });
}

// ─── presets + run dialog ──────────────────────────────────────────────────
$('runBtn').onclick = async () => {
  const wf = S.workflows.find((w) => w.id === $('wfSel').value);
  if (!wf) return;
  if (!wf.ok) { $('sideMsg').className = 'msg bad'; $('sideMsg').textContent = wf.error; return; }
  const names = Object.keys(wf.inputs || {});
  if (!names.length) return startRun(wf.id, {});

  const presets = await api(`/api/presets?workflow=${wf.id}`).catch(() => []);
  $('dlgTitle').textContent = wf.name;
  $('dlgPresets').innerHTML = presets.map((p) =>
    `<button type="button" class="chip" data-ps="${esc(p.id)}">${esc(p.name)}
       <b>${p.uses}×</b></button>`).join('');
  $('dlgFields').innerHTML = names.map((n) => `
    <div class="f2"><label for="in-${esc(n)}">${esc(n)}</label>
    <input id="in-${esc(n)}" placeholder="${esc(wf.inputs[n])}"></div>`).join('');

  document.querySelectorAll('[data-ps]').forEach((el) => {
    el.onclick = () => {
      const p = presets.find((x) => x.id === el.dataset.ps);
      Object.entries(p.inputs || {}).forEach(([k, v]) => { if ($(`in-${k}`)) $(`in-${k}`).value = v; });
      if (p.model) $('mdSel').value = p.model;
      $('inputsDlg').dataset.preset = p.id;
    };
  });

  const dlg = $('inputsDlg');
  delete dlg.dataset.preset;
  dlg.showModal();
  setTimeout(() => dlg.querySelector('input')?.focus(), 30);
  dlg.onclose = () => {
    if (dlg.returnValue !== 'go') return;
    const inputs = {};
    names.forEach((n) => { inputs[n] = $(`in-${n}`).value.trim(); });
    startRun(wf.id, inputs, dlg.dataset.preset);
  };
};

async function startRun(workflow, inputs, preset) {
  S.lastInputs = inputs;
  try {
    const r = await api('/api/runs', json({
      workflow, inputs, preset, model: $('mdSel').value, context: S.ctx,
    }));
    await loadRuns();
    openRun(r.id);
  } catch (e) {
    $('sideMsg').className = 'msg bad'; $('sideMsg').textContent = e.message;
  }
}

function openPresetDialog(inputs, model) {
  const dlg = $('presetDlg');
  $('psName').value = '';
  $('psWhat').textContent = Object.entries(inputs || {})
    .map(([k, v]) => `${k}=${String(v).slice(0, 40)}`).join('  ');
  dlg.showModal();
  setTimeout(() => $('psName').focus(), 30);
  dlg.onclose = async () => {
    if (dlg.returnValue !== 'save' || !$('psName').value.trim()) return;
    await api('/api/presets', json({
      workflow: S.workflow, name: $('psName').value.trim(),
      inputs, model: model || $('mdSel').value,
    }));
    $('sideMsg').className = 'msg ok'; $('sideMsg').textContent = 'Preset saved.';
    showIdle();
  };
}

$('stopBtn').onclick = () => S.run && api(`/api/runs/${S.run}/stop`, { method: 'POST' });

function openRun(id) {
  if (S.es) { S.es.close(); S.es = null; }
  clearInterval(S.timer);
  S.run = id; S.nodes.clear(); S.order = [];
  S.tokensIn = S.tokensOut = 0; S.started = Date.now();
  document.querySelectorAll('[data-run]').forEach((el) =>
    el.setAttribute('aria-current', String(el.dataset.run === id)));
  $('main').innerHTML = '';
  $('barRun').textContent = id;
  setBar();

  S.es = new EventSource(`/api/runs/${id}/events`);
  S.es.onmessage = (m) => { try { handle(JSON.parse(m.data)); } catch { /* skip */ } };
  const done = () => { if (S.es) { S.es.close(); S.es = null; } setActive(false); };
  S.es.addEventListener('closed', done);
  S.es.onerror = done;
  S.timer = setInterval(setBar, 500);
  loadFiles();
}

function setActive(on) {
  S.active = on;
  $('runBtn').hidden = on; $('stopBtn').hidden = !on;
  if (!on) { $('barNode').textContent = ''; loadFiles(); loadRuns(); }
}

function setBar() {
  $('barIn').textContent = S.tokensIn.toLocaleString();
  $('barOut').textContent = S.tokensOut.toLocaleString();
  if (S.started) {
    const s = Math.round((Date.now() - S.started) / 1000);
    $('barTime').textContent = s > 90 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${s}s`;
  }
  $('gauge').style.width = `${Math.min(100, (S.tokensIn / S.ctx) * 100)}%`;
}

// ─── events ────────────────────────────────────────────────────────────────
function handle(ev) {
  const d = ev.data || {};
  switch (ev.kind) {
    case 'run.start': {
      setActive(true);
      S.started = ev.ts * 1000;
      const wf = S.workflows.find((w) => w.id === S.workflow);
      $('main').innerHTML = `
        <div class="head"><h1>${esc(d.workflow)}</h1><span class="id">${esc(S.run)}</span></div>
        <p class="desc">${esc(wf?.description || '')}</p>
        <div class="bars" id="bars"></div><div id="nodes"></div>`;
      S.order = d.nodes.map((n) => n.id);
      $('bars').innerHTML = d.nodes.map((n) =>
        `<i data-s="pending" id="bar-${esc(n.id)}" title="${esc(n.title || n.id)}"></i>`).join('');
      d.nodes.forEach(addNode);
      break;
    }
    case 'node.start': {
      const n = S.nodes.get(d.id); if (!n) break;
      setNodeStatus(d.id, 'running', '●');
      n.body.hidden = false;
      $('barNode').textContent = `▸ ${d.title || d.id}`;
      n.el.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      break;
    }
    case 'node.text': {
      const n = S.nodes.get(d.id); if (!n) break;
      n.textNode.appendData(d.t);
      n.stream.scrollTop = n.stream.scrollHeight;
      S.tokensOut += Math.max(1, Math.round(d.t.length / 3.6));
      break;
    }
    case 'tool.start': {
      const n = S.nodes.get(d.id); if (!n) break;
      const args = Object.entries(d.args || {})
        .map(([k, v]) => `${k}=${String(v).slice(0, 44)}`).join(' ');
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
    case 'node.stuck': case 'node.nudge': case 'node.warning': {
      const n = S.nodes.get(d.id); if (!n) break;
      const w = document.createElement('div');
      w.className = 'warn';
      w.textContent = d.message
        || (ev.kind === 'node.stuck'
          ? `${d.tool} kept failing — told it to stop and read the error.`
          : 'Said it would act but did not — nudged once.');
      n.body.appendChild(w);
      break;
    }
    case 'node.end': {
      const n = S.nodes.get(d.id); if (!n) break;
      setNodeStatus(d.id, d.status,
        { done: '✓', failed: '✕', skipped: '⊘' }[d.status] || '○');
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
    case 'run.end': {
      setActive(false);
      S.tokensIn = d.tokens_in ?? S.tokensIn;
      S.tokensOut = d.tokens_out ?? S.tokensOut;
      setBar();
      if (Object.keys(S.lastInputs).length) {
        const foot = document.createElement('div');
        foot.className = 'tip';
        foot.innerHTML = `<span class="x">Run finished.
          <span class="why">Save these inputs to run it again in one click.</span></span>
          <button class="btn btn-sm" id="savePs">Save as preset</button>`;
        $('main').appendChild(foot);
        $('savePs').onclick = () => openPresetDialog(S.lastInputs, $('mdSel').value);
      }
      loadWorkflows();
      break;
    }
    case 'run.error': {
      const e = document.createElement('div');
      e.className = 'err'; e.textContent = d.message;
      $('main').appendChild(e);
      break;
    }
    default: break;
  }
}

function setNodeStatus(id, status, glyph) {
  const n = S.nodes.get(id); if (!n) return;
  n.el.dataset.status = status;
  n.el.querySelector('.g').textContent = glyph;
  const bar = $(`bar-${id}`);
  if (bar) bar.dataset.s = status;
}

function addNode(n) {
  const el = document.createElement('div');
  el.className = 'node';
  el.dataset.status = 'pending';
  el.innerHTML = `
    <div class="node-h"><span class="g">○</span>
      <span class="kind">${esc(n.kind)}</span>
      <span class="t">${esc(n.title || n.id)}</span>
      <span class="meta"></span></div>
    <div class="node-b" hidden><div class="stream"></div><div class="calls"></div></div>`;
  const body = el.querySelector('.node-b');
  el.querySelector('.node-h').onclick = () => { body.hidden = !body.hidden; };
  $('nodes').appendChild(el);
  const stream = el.querySelector('.stream');
  const textNode = document.createTextNode('');
  stream.appendChild(textNode);
  S.nodes.set(n.id, { el, body, stream, textNode,
                      calls: el.querySelector('.calls'), pending: null });
}

// ─── side panel ────────────────────────────────────────────────────────────
document.querySelectorAll('.tab').forEach((t) => {
  t.onclick = async () => {
    document.querySelectorAll('.tab').forEach((x) =>
      x.setAttribute('aria-selected', String(x === t)));
    ['files', 'source', 'agents'].forEach((p) => { $(`pane-${p}`).hidden = t.dataset.pane !== p; });
    $('saveBtn').hidden = t.dataset.pane !== 'source';
    $('newAgentBtn').hidden = t.dataset.pane !== 'agents';
    if (t.dataset.pane === 'agents') loadAgents();
  };
});

async function loadAgents() {
  const r = await api('/api/agents');
  S.agents = r.agents;
  $('pane-agents').innerHTML = r.agents.map((a) => `
    <div class="ag" data-ag="${esc(a.name)}">
      <h4>${esc(a.name)}${a.builtin ? '' : ' <span class="tag">yours</span>'}</h4>
      <p>${esc(a.description || 'No description.')}</p></div>`).join('')
    + (r.problems.length ? `<div class="err">${r.problems.map(esc).join('<br>')}</div>` : '');
  document.querySelectorAll('[data-ag]').forEach((el) => {
    el.onclick = () => openAgent(S.agents.find((a) => a.name === el.dataset.ag));
  });
}

function openAgent(a) {
  $('agName').value = a?.name || '';
  $('agDesc').value = a?.description || '';
  $('agTemp').value = a?.temperature ?? 0.3;
  $('agTools').value = (a?.tools || []).join(', ');
  $('agPrompt').value = a?.prompt || '';
  const dlg = $('agentDlg');
  dlg.showModal();
  dlg.onclose = async () => {
    if (dlg.returnValue !== 'save') return;
    try {
      await api('/api/agents', json({
        name: $('agName').value.trim(),
        description: $('agDesc').value.trim(),
        temperature: parseFloat($('agTemp').value) || 0.3,
        tools: $('agTools').value.split(',').map((s) => s.trim()).filter(Boolean),
        prompt: $('agPrompt').value,
      }));
      $('sideMsg').className = 'msg ok'; $('sideMsg').textContent = 'Agent saved.';
      loadAgents();
    } catch (e) {
      $('sideMsg').className = 'msg bad'; $('sideMsg').textContent = e.message;
    }
  };
}

$('newAgentBtn').onclick = () => openAgent(null);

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
        $('pane-files').innerHTML = `<div class="file" id="backBtn"><span>← back</span></div>
           <pre class="code">${esc(r.content)}</pre>`;
        $('backBtn').onclick = loadFiles;
      };
    });
  } catch { /* no workspace yet */ }
}

$('saveBtn').onclick = async () => {
  const r = await api(`/api/workflows/${S.workflow}`, json({ source: $('src').value }));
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
