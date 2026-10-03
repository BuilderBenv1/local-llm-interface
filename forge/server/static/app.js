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
      $('dot').className = 'dot bad'; $('statusTx').textContent = 'no ollama';
      $('runBtn').disabled = true;
      S.models = [];
      S.claude = s.claude || { available: false, models: [] };
      S.kimi = s.kimi || { available: false, models: [] };
      renderModels();
      return;
    }
    $('dot').className = 'dot ok'; $('statusTx').textContent = 'ready';
    $('runBtn').disabled = false;
    S.models = s.models;
    S.claude = s.claude || { available: false, models: [] };
    S.kimi = s.kimi || { available: false, models: [] };
    renderModels();
  } catch {
    $('dot').className = 'dot bad'; $('statusTx').textContent = 'offline';
  }
}

function renderModels() {
  const keep = $('mdSel').value;
  const local = (S.models || []).map((m) => {
    const short = m.name.includes('/') ? m.name.split('/').pop() : m.name;
    return `<option value="${esc(m.name)}">${esc(short)}</option>`;
  }).join('');
  const opts = (list) => (list || []).map((m) =>
    `<option value="${esc(m.name)}">${esc(m.label)}</option>`).join('');
  const claude = opts((S.claude || {}).models);
  const kimi = opts((S.kimi || {}).models);

  // Hosted engines are grouped under one heading that says what they do, so
  // the boundary is read once rather than inferred per model.
  const away = (claude && S.claude.available ? claude : '')
             + (kimi && S.kimi.available ? kimi : '');

  $('mdSel').innerHTML =
    (local ? `<optgroup label="On this machine">${local}</optgroup>` : '') +
    (away ? `<optgroup label="Leaves this machine">${away}</optgroup>` : '');

  if (keep && [...$('mdSel').options].some((o) => o.value === keep)) {
    $('mdSel').value = keep;
    return;
  }
  // Mid-size instruct models drive agents better locally than the biggest
  // one: the big model is slower by more than it is better.
  const pref = (S.models || []).findIndex((m) => /qwen3.*(8b|9b|7b)|ornith/i.test(m.name));
  if (pref >= 0) $('mdSel').selectedIndex = pref;
}

const isClaude = (m) => String(m || '').startsWith('claude:');
const isKimi = (m) => String(m || '').startsWith('kimi:');
const isRemote = (m) => isClaude(m) || isKimi(m);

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
    case 'node.text.reset': {
      // That turn was a tool call, not output. Drop what it streamed.
      const n = S.nodes.get(d.id); if (!n) break;
      n.textNode.data = '';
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

// ─── ask ───────────────────────────────────────────────────────────────────
const A = { mode: 'build', chats: [], chat: null, think: false, tools: true, busy: false };

function setMode(mode) {
  A.mode = mode;
  const build = mode === 'build';
  const ask = mode === 'ask';
  const models = mode === 'models';
  const costs = mode === 'costs';
  $('modeBuild').setAttribute('aria-pressed', String(build));
  $('modeAsk').setAttribute('aria-pressed', String(ask));
  $('modeModels').setAttribute('aria-pressed', String(models));
  $('modeCosts').setAttribute('aria-pressed', String(costs));
  $('main').hidden = !build;
  $('ask').hidden = !ask;
  $('models').hidden = !models;
  $('costs').hidden = !costs;
  $('wfPick').hidden = !build;
  $('runBtn').hidden = !build;
  $('newBtn').hidden = !build;
  if (build) {
    $('railHead').textContent = 'Workflows';
    loadWorkflows(); loadRuns();
    return;
  }
  if (costs) {
    $('railHead').textContent = 'Costs';
    $('wfList').innerHTML = `<p class="msg" style="white-space:normal">One task is a
      chat turn or a workflow step, with every call it made. Kimi reports no
      cost; Claude's is the API-equivalent figure, not subscription spend.</p>`;
    loadCosts();
    return;
  }
  if (models) {
    $('railHead').textContent = 'Installed';
    labelScanButton();
    renderInstalled();
    loadModels();
    return;
  }
  $('railHead').textContent = 'Chats';
  loadChats();
  $('say').focus();
}

function renderInstalled() {
  $('wfList').innerHTML = (S.models || []).map((m) => {
    const short = m.name.includes('/') ? m.name.split('/').pop() : m.name;
    return `<button class="item"><span class="st done"></span>${esc(short)}
      <span class="sub">${m.context ? `${Math.round(m.context / 1024)}k context` : ''}</span>
      </button>`;
  }).join('') || '<p class="msg">Nothing installed.</p>';
  $('runList').innerHTML = '';
}

async function loadChats() {
  A.chats = await api('/api/chats').catch(() => []);
  $('wfList').innerHTML = `
    <button class="btn btn-sm" id="newChatBtn" style="width:100%;margin:2px 0 8px">
      New chat</button>` + A.chats.map((c) => `
    <button class="item" data-chat="${esc(c.id)}" aria-current="${c.id === A.chat}">
      ${esc(c.title)}<span class="sub">${c.messages} messages</span></button>`).join('');
  $('newChatBtn').onclick = newChat;
  document.querySelectorAll('[data-chat]').forEach((el) => {
    el.onclick = () => openChat(el.dataset.chat);
  });
  $('runList').innerHTML = '';
}

async function newChat() {
  const c = await api('/api/chats', json({ model: $('mdSel').value, think: A.think }));
  A.chat = c.id;
  $('thread').innerHTML = '';
  syncRegen();
  await loadChats();
  $('say').focus();
}

async function openChat(id) {
  const c = await api(`/api/chats/${id}`);
  A.chat = id;
  A.think = !!c.think;
  $('thinkTgl').setAttribute('aria-pressed', String(A.think));
  if (c.model) $('mdSel').value = c.model;
  $('thread').innerHTML = '';
  if (c.summary) fold(`compacted ${c.compactions}×  ·  earlier turns kept as notes`);
  (c.messages || []).forEach((m) => {
    const tag = m.engine === 'claude' ? `claude:${m.model || ''}`
      : m.engine === 'kimi' ? `kimi:${m.model || ''}`
      : AVOIDED.includes(m.engine) ? `${m.engine}:${m.model || ''}`
      : (m.model || 'local');
    const t = turn(m.role === 'user' ? 'you' : 'me', m.role === 'user' ? '' : tag);
    t.say.textContent = m.content;
    if (m.cost) t.cost.textContent = `$${Number(m.cost).toFixed(4)}`;
    (m.tools || []).forEach((x) => call(t, x.tool, x.ok, x.error));
  });
  scroll();
  syncRegen();
  await loadChats();
}

// Turns answered without any model: from cache, by code, or a classifier.
const AVOIDED = ['cache', 'code', 'classifier'];
const avoidedName = (model) => {
  const [kind, label] = String(model || '').split(':');
  if (!AVOIDED.includes(kind)) return '';
  return kind === 'cache' ? 'cache · no model' : `${kind} · ${label} · no model`;
};

function turn(who, model) {
  const el = document.createElement('div');
  el.className = `turn ${who}`;
  // Which engine answered is stated on every turn. In a tool whose whole
  // purpose is comparing local against Claude - and keeping some work away
  // from Claude entirely - that is not decoration.
  const name = avoidedName(model) || (isClaude(model) ? model.slice(7)
    : isKimi(model) ? model.slice(5).split('/').pop()
    : 'local');
  const badge = who === 'me' && model
    ? `<span class="eng ${isRemote(model) ? 'off' : 'on'}">${esc(name)}</span>`
    : '';
  el.innerHTML = `<div class="who">${who === 'you' ? 'You' : 'Forge'}${badge}
    <span class="cost"></span></div>
    <div class="calls"></div><div class="say"></div>`;
  $('thread').appendChild(el);
  return { el, say: el.querySelector('.say'), calls: el.querySelector('.calls'),
           cost: el.querySelector('.cost'), badge: el.querySelector('.eng') };
}

function call(t, tool, ok, error) {
  const row = document.createElement('div');
  row.className = `call ${ok === null ? '' : ok ? 'ok' : 'no'}`;
  row.innerHTML = `<span class="n">${esc(tool)}</span>
    <span class="a">${esc(error || '')}</span>
    <span class="r">${ok === null ? '…' : ok ? 'ok' : 'failed'}</span>`;
  t.calls.appendChild(row);
  return row;
}

function fold(text) {
  const el = document.createElement('div');
  el.className = 'fold';
  el.innerHTML = `<span>${esc(text)}</span>`;
  $('thread').appendChild(el);
}

const scroll = () => { $('thread').scrollTop = $('thread').scrollHeight; };

function setBusy(on) {
  A.busy = on;
  $('sendBtn').disabled = on;
  $('sendBtn').textContent = on ? 'Thinking' : 'Send';
  syncRegen();
}

// Regenerate is offered only when the thread ends on an answer.
function syncRegen() {
  const last = $('thread').lastElementChild;
  $('regenBtn').hidden = A.busy || !A.chat || !last || !last.matches('.turn.me');
}

async function send(regenerate = false) {
  const text = regenerate ? '' : $('say').value.trim();
  if ((!text && !regenerate) || A.busy) return;
  if (regenerate) {
    $('thread').lastElementChild?.remove();
  } else {
    if (!A.chat) await newChat();
    $('say').value = '';
    $('say').style.height = 'auto';
    turn('you').say.textContent = text;
  }

  const me = turn('me', $('mdSel').value);
  me.el.dataset.live = 'true';
  scroll();
  setBusy(true);

  let pending = null;
  try {
    const r = await fetch(`/api/chats/${A.chat}/send`, json({
      text, regenerate, think: A.think, tools: A.tools,
      model: $('mdSel').value, context: S.ctx,
    }));
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);

    // Server-sent events over POST, so this is read by hand rather than with
    // EventSource. Frames are split on the blank line that terminates each one.
    const reader = r.body.getReader();
    const decode = new TextDecoder();
    const FRAME_END = String.fromCharCode(10, 10);
    let buffer = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decode.decode(value, { stream: true });
      const frames = buffer.split(FRAME_END);
      buffer = frames.pop();
      for (const frame of frames) {
        const kind = /^event: (.*)$/m.exec(frame)?.[1];
        const raw = /^data: (.*)$/m.exec(frame)?.[1];
        if (!kind || !raw) continue;
        let d = {};
        try { d = JSON.parse(raw); } catch { continue; }

        if (kind === 'text') { me.say.textContent += d.t; scroll(); }
        else if (kind === 'text.reset') me.say.textContent = '';
        else if (kind === 'engine' && AVOIDED.includes(d.engine) && me.badge) {
          me.badge.textContent = avoidedName(`${d.engine}:${d.model}`);
        }
        else if (kind === 'engine' && d.streams === false) {
          me.cost.textContent = 'working — this engine answers in one go';
        }
        else if (kind === 'compacting') fold('compacting — folding older turns into notes');
        else if (kind === 'tool.start') { pending = call(me, d.tool, null, ''); scroll(); }
        else if (kind === 'tool.done' && pending) {
          pending.className = `call ${d.ok ? 'ok' : 'no'}`;
          pending.querySelector('.r').textContent = d.ok ? 'ok' : 'failed';
          if (!d.ok && d.error) pending.querySelector('.a').textContent = d.error.slice(0, 110);
          pending = null;
        } else if (kind === 'done') {
          me.cost.textContent = d.cost ? `$${Number(d.cost).toFixed(4)}` : '';
        } else if (kind === 'error') {
          me.say.textContent = d.message || 'Something went wrong.';
          me.el.classList.add('bad');
        }
      }
    }
  } catch (e) {
    me.say.textContent = e.message;
  } finally {
    delete me.el.dataset.live;
    setBusy(false);
    scroll();
    loadChats();
    $('say').focus();
  }
}

// ─── costs ─────────────────────────────────────────────────────────────────
// Cost per task, not per token, is the headline number.
const C = { by: 'task_type' };

const usd = (v) => (v === null || v === undefined) ? '—'
  : v === 0 ? '$0' : v < 0.01 ? `$${v.toFixed(5)}` : `$${v.toFixed(4)}`;
const pct = (v) => (v === null || v === undefined) ? '—' : `${(v * 100).toFixed(0)}%`;
const ms = (v) => (v === null || v === undefined) ? '—'
  : v >= 1000 ? `${(v / 1000).toFixed(1)}s` : `${Math.round(v)}ms`;
const na = (v) => (v === null || v === undefined) ? ' class="na"' : '';

function costRange() {
  const iso = (d) => d.toISOString().slice(0, 10);
  if (!$('cEnd').value) $('cEnd').value = iso(new Date());
  if (!$('cStart').value) $('cStart').value = iso(new Date(Date.now() - 29 * 864e5));
  return `start=${$('cStart').value}&end=${$('cEnd').value}`;
}

async function loadCosts() {
  const q = costRange();
  let d;
  try {
    d = await api(`/api/ledger/summary?${q}&by=${C.by}`);
  } catch (e) {
    $('clist').innerHTML = `<p class="msg bad">${esc(e.message)}</p>`;
    return;
  }
  const t = d.totals;
  const tile = (label, value, note, lead) => `<div class="tile${lead ? ' lead' : ''}">
    <span class="sign">${label}</span><b>${value}</b>${note ? `<small>${note}</small>` : ''}</div>`;
  const tiles = `<div class="tiles">
    ${tile('Median cost per task', usd(t.median_cost_usd), `p90 ${usd(t.p90_cost_usd)}`, true)}
    ${tile('Tasks', t.tasks.toLocaleString(), `${t.avoided_tasks} answered without a model`)}
    ${tile('Acceptance', pct(t.acceptance_rate), `${t.judged} judged · ${t.unjudged} still open`)}
    ${tile('Escalation', pct(t.escalation_rate), `retried ${pct(t.retry_rate)} · failed ${pct(t.failure_rate)}`)}
    ${tile('Total cost', usd(t.total_cost_usd), t.unknown_cost_tasks
      ? `+ ${t.unknown_cost_tasks} tasks of unknown cost` : 'every cost known')}
  </div>`;
  const notes = [];
  if (t.unknown_cost_tasks) notes.push(`${t.unknown_cost_tasks} tasks have an unknown cost and are left out of the cost figures`);
  if (t.unjudged) notes.push(`rates are over judged tasks only`);

  const rows = d.groups.map((g) => `<tr>
    <td>${esc(g.key)}</td>
    <td>${g.tasks}</td>
    <td class="lead"${na(g.median_cost_usd)}>${usd(g.median_cost_usd)}</td>
    <td${na(g.p90_cost_usd)}>${usd(g.p90_cost_usd)}</td>
    <td${na(g.acceptance_rate)}>${pct(g.acceptance_rate)}</td>
    <td${na(g.escalation_rate)}>${pct(g.escalation_rate)}</td>
    <td>${g.judged}</td>
    <td>${g.model_calls}</td>
    <td>${g.avoided_calls}</td>
    <td${na(g.median_latency_ms)}>${ms(g.median_latency_ms)}</td>
    <td${g.unknown_cost_tasks ? '' : ' class="na"'}>${g.unknown_cost_tasks || '—'}</td>
  </tr>`).join('');
  const table = d.groups.length ? `<h3 class="ch">By ${C.by === 'route' ? 'route' : 'task type'}</h3>
    <div class="cwrap"><table class="ctab"><thead><tr>
      <th>${C.by === 'route' ? 'Route' : 'Task type'}</th><th>Tasks</th>
      <th>Median / task</th><th>p90 / task</th><th>Accepted</th><th>Escalated</th>
      <th>Judged</th><th>Model calls</th><th>Avoided</th><th>Median latency</th>
      <th>Unknown cost</th></tr></thead><tbody>${rows}</tbody></table></div>`
    : '<p class="msg">No tasks in this range yet.</p>';

  const recent = await api(`/api/ledger/tasks?${q}&limit=25`).catch(() => []);
  const rrows = recent.map((r) => `<tr>
    <td>${esc(r.task_type)} · ${esc(r.route)}</td>
    <td>${esc((r.created_at || '').replace('T', ' ').slice(0, 19))}</td>
    <td class="${r.unknown_cost_calls ? 'na' : 'lead'}">${r.unknown_cost_calls ? '—' : usd(r.cost_usd)}</td>
    <td>${r.model_calls}</td><td>${r.avoided_calls}</td>
    <td>${ms(r.latency_ms)}</td><td>${esc(r.final_outcome)}</td></tr>`).join('');
  const recentTable = recent.length ? `<h3 class="ch">Recent tasks</h3>
    <div class="cwrap"><table class="ctab"><thead><tr><th>Task</th><th>Started (UTC)</th><th>Cost</th>
    <th>Model calls</th><th>Avoided</th><th>Model time</th><th>Outcome</th></tr></thead>
    <tbody>${rrows}</tbody></table></div>` : '';

  $('clist').innerHTML = tiles
    + (notes.length ? `<p class="cnote">${esc(notes.join(' · '))}</p>` : '')
    + table + '<div id="savings"></div>' + recentTable;
  C.taskTypes = d.groups.map((g) => g.key);
  if (C.by !== 'task_type') {
    const byType = await api(`/api/ledger/summary?${q}&by=task_type`).catch(() => null);
    if (byType) C.taskTypes = byType.groups.map((g) => g.key);
  }
  loadSavings(q);
}

// Savings against a pinned baseline. A saving is never shown without the
// acceptance rate it was achieved at, side by side.
async function loadSavings(q) {
  const [rep, bases, rates] = await Promise.all([
    api(`/api/ledger/savings?${q}`).catch((e) => ({ error: e.message })),
    api('/api/ledger/baselines').catch(() => []),
    C.rates ? Promise.resolve(C.rates) : api('/api/ledger/rates').catch(() => ({ rates: {} })),
  ]);
  C.rates = rates;
  const fx = rep.currency && rep.currency.gbp_per_usd;
  const money = (usd, gbp) => {
    if (usd === null || usd === undefined) return '—';
    const sign = usd < 0 ? '-' : '';
    // Below a pound, pennies would round a real saving to £0.00.
    const g = Math.abs(gbp ?? 0);
    return gbp !== null && gbp !== undefined
      ? `${sign}£${g.toFixed(g >= 1 ? 2 : 4)}` : `${sign}${usd2(Math.abs(usd))}`;
  };
  const usd2 = (v) => v >= 1 ? `$${v.toFixed(2)}` : `$${v.toFixed(4)}`;
  const models = Object.entries(rates.rates || {})
    .filter(([k]) => !k.startsWith('claude-'))
    .map(([k, r]) => `<option value="${esc(k)}">${esc(r.label || k)}</option>`).join('');
  const types = [...new Set([...(C.taskTypes || []), ...bases.map((b) => b.task_type)])];

  const chips = bases.map((b) => `<span class="chip">${esc(b.task_type)}<b>${esc(b.describe)}</b>
    <button data-unpin="${esc(b.task_type)}" title="Retire this baseline">×</button></span>`).join('')
    || '<span class="msg">No baselines pinned. A saving needs something to be measured against.</span>';

  const form = `<div class="pinrow">
    <span class="sign">Pin baseline</span>
    <input type="text" id="bType" list="bTypes" placeholder="task type">
    <datalist id="bTypes">${types.map((t) => `<option value="${esc(t)}">`).join('')}</datalist>
    <select id="bKind"><option value="model">every task on a model</option>
      <option value="period">measured over a period</option></select>
    <select id="bModel">${models}</select>
    <input type="date" id="bFrom" hidden><input type="date" id="bTo" hidden>
    <button class="btn btn-sm" id="bPin">Pin</button>
    <span class="msg" id="bMsg"></span></div>`;

  let body = '';
  if (rep.error) {
    body = `<p class="msg bad">${esc(rep.error)}</p>`;
  } else {
    // Saving and acceptance lead, side by side, so neither can scroll out of
    // view without the other.
    const rows = rep.rows.filter((r) => r.baseline).map((r) => `<tr>
      <td>${esc(r.task_type)}${r.quality_warning ? ' ⚠' : ''}
        <small style="display:block;color:var(--dim)">${esc(r.baseline)}${r.estimate ? ' · estimate' : ''}</small></td>
      <td class="lead">${money(r.saving_usd, r.saving_gbp)}</td>
      <td>${r.saving_pct === null ? '—' : pct(r.saving_pct)}</td>
      <td class="${r.quality_warning ? 'warn' : ''}">${pct(r.actual_acceptance)}</td>
      <td${na(r.baseline_acceptance)}>${r.baseline_acceptance === null ? 'not measured' : pct(r.baseline_acceptance)}</td>
      <td${na(r.actual_cost_per_task)}>${r.actual_cost_per_task === null ? '—' : usd(r.actual_cost_per_task)}</td>
      <td${na(r.baseline_cost_per_task)}>${r.baseline_cost_per_task === null ? '—' : usd(r.baseline_cost_per_task)}</td>
      <td>${r.compared_tasks}</td></tr>`).join('');
    const t = rep.totals;
    const total = t.compared_tasks ? `<tr>
      <td><b>Total</b></td>
      <td class="lead">${money(t.saving_usd, t.saving_gbp)}</td><td>${t.saving_pct === null ? '—' : pct(t.saving_pct)}</td>
      <td>${pct(t.actual_acceptance)}</td><td>${t.baseline_acceptance === null ? 'not measured' : pct(t.baseline_acceptance)}</td>
      <td></td><td></td><td>${t.compared_tasks}</td></tr>` : '';
    const notes = [rep.currency.note];
    if (t.includes_estimates) notes.push(`estimates reprice the same tokens at list rates as of ${rep.rates_as_of}`);
    if (t.stale_rates) notes.push(`⚠ that price list is ${rep.rates_age.age_days} days old — recheck forge/ledger/rates.json`);
    if (t.quality_warnings.length) notes.push(`⚠ acceptance fell for: ${t.quality_warnings.join(', ')}`);
    body = rows ? `<div class="cwrap"><table class="ctab"><thead><tr>
        <th>Task type · baseline</th><th>Saving</th><th>Saving %</th>
        <th>Accepted now</th><th>Accepted at baseline</th>
        <th>Cost / task now</th><th>Baseline / task</th><th>Compared</th></tr></thead>
        <tbody>${rows}${total}</tbody></table></div>
        <p class="cnote" style="margin-top:-12px">${esc(notes.join(' · '))}</p>
        <div class="exports"><span class="sign">Export</span>
          <a class="btn btn-sm" href="/api/ledger/savings?${q}&format=csv">CSV</a>
          <a class="btn btn-sm" href="/api/ledger/savings?${q}&format=md">Client summary (Markdown)</a></div>`
      : '<p class="msg">Pin a baseline for a task type to see savings.</p>';
  }
  const box = $('savings');
  if (!box) return;
  box.innerHTML = `<h3 class="ch">Savings</h3><div class="blist">${chips}</div>${form}${body}`;

  $('bKind').onchange = () => {
    const period = $('bKind').value === 'period';
    $('bModel').hidden = period; $('bFrom').hidden = !period; $('bTo').hidden = !period;
  };
  $('bPin').onclick = async () => {
    try {
      await api('/api/ledger/baselines', json({
        task_type: $('bType').value.trim(), kind: $('bKind').value, model: $('bModel').value,
        period_start: $('bFrom').value, period_end: $('bTo').value,
      }));
      loadSavings(q);
    } catch (e) { $('bMsg').textContent = e.message; $('bMsg').className = 'msg bad'; }
  };
  box.querySelectorAll('[data-unpin]').forEach((b) => {
    b.onclick = async () => {
      await api(`/api/ledger/baselines/${encodeURIComponent(b.dataset.unpin)}`, { method: 'DELETE' });
      loadSavings(q);
    };
  });
}

// ─── models ────────────────────────────────────────────────────────────────
const M = { scan: null, busy: false };

const ago = (t) => {
  if (!t) return 'never scanned';
  const mins = Math.round((Date.now() / 1000 - t) / 60);
  if (mins < 60) return `scanned ${mins}m ago`;
  const hrs = Math.round(mins / 60);
  return hrs < 48 ? `scanned ${hrs}h ago` : `scanned ${Math.round(hrs / 24)}d ago`;
};

async function loadModels() {
  const d = await api('/api/discover').catch(() => null);
  if (!d) return;
  M.scan = d;
  const hw = d.hardware || {};
  $('rigGpu').textContent = hw.gpu || 'no GPU detected';
  $('rigMem').textContent = hw.vram_gb
    ? `${hw.vram_gb}GB VRAM · ${hw.budget_gb}GB usable · ${hw.ram_gb}GB RAM`
    : `${hw.ram_gb || '?'}GB RAM`;
  $('scanWhen').textContent = d.error ? d.error : ago(d.at);
  renderModels_();
}

function renderModels_() {
  const list = (M.scan && M.scan.models) || [];
  if (!list.length) {
    $('mlist').innerHTML = `<p class="msg">No scan yet. Press Scan now — it
      reads Hugging Face, sizes each model against your card, and judges the
      ones that fit against what you actually build.</p>`;
    return;
  }
  $('mlist').innerHTML = list.map((m) => {
    const v = m.verdict || {};
    const fit = v.fit || 'unknown';
    const pick = m.pick;
    const cls = fit === 'too big' ? 'toobig' : esc(fit);
    return `<div class="card" data-fit="${esc(fit)}">
      <div class="line">
        <span class="verdict ${cls}">${esc(fit)}</span>
        <h3>${esc(m.id)}</h3>
      </div>
      ${v.use ? `<p>${esc(v.use)}</p>` : ''}
      ${v.why ? `<p class="why">${esc(v.why)}</p>` : ''}
      <div class="foot">
        <span>${esc(m.params || '?')}</span>
        <span>${pick ? `${esc(pick.label)} · ${pick.size_gb}GB` : 'no fit'}</span>
        <span>${(m.downloads || 0).toLocaleString()} pulls</span>
        <span class="pbar"><i></i></span>
        ${pick && fit !== 'installed'
          ? `<button class="btn btn-sm" data-pull="${esc(pick.pull)}">Install</button>`
          : ''}
        ${fit === 'installed'
          ? `<button class="btn btn-sm" data-rm="${esc(m.id)}">Remove</button>` : ''}
      </div></div>`;
  }).join('');

  document.querySelectorAll('[data-pull]').forEach((el) => {
    el.onclick = () => installModel(el.dataset.pull, el);
  });
  document.querySelectorAll('[data-rm]').forEach((el) => {
    el.onclick = () => removeModel(el.dataset.rm, el);
  });
}

async function installModel(name, btn) {
  const card = btn.closest('.card');
  const bar = card.querySelector('.pbar i');
  btn.disabled = true; btn.textContent = 'Pulling';
  try {
    const r = await fetch('/api/models/pull', json({ name }));
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    const reader = r.body.getReader();
    const decode = new TextDecoder();
    const FRAME_END = String.fromCharCode(10, 10);
    let buffer = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decode.decode(value, { stream: true });
      const frames = buffer.split(FRAME_END);
      buffer = frames.pop();
      for (const frame of frames) {
        const kind = /^event: (.*)$/m.exec(frame)?.[1];
        const raw = /^data: (.*)$/m.exec(frame)?.[1];
        if (!kind || !raw) continue;
        let d = {}; try { d = JSON.parse(raw); } catch { continue; }
        if (kind === 'progress') { bar.style.width = `${d.percent}%`; btn.textContent = `${d.percent}%`; }
        else if (kind === 'done') {
          btn.textContent = d.ok ? 'Installed' : 'Failed';
          if (!d.ok) { card.querySelector('.why').textContent = d.message; btn.disabled = false; }
          else { bar.style.width = '100%'; await loadStatus(); }
        }
      }
    }
  } catch (e) {
    btn.textContent = 'Failed'; btn.disabled = false;
    $('scanWhen').textContent = e.message;
  }
}

async function removeModel(id, btn) {
  const installed = (S.models || []).find((m) => m.name.toLowerCase().includes(id.toLowerCase()));
  if (!installed) return;
  btn.disabled = true; btn.textContent = 'Removing';
  try {
    await api('/api/models/remove', json({ name: installed.name }));
    btn.textContent = 'Removed';
    await loadStatus();
  } catch (e) {
    btn.textContent = 'Remove'; btn.disabled = false;
    $('scanWhen').textContent = e.message;
  }
}

async function runScan(judge) {
  if (M.busy) return;
  M.busy = true;
  const label = !judge || !isRemote(judge) ? 'Scanning'
    : isKimi(judge) ? 'Asking Kimi' : 'Asking Claude';
  $('scanBtn').disabled = true; $('scanClaudeBtn').disabled = true;
  $('scanWhen').textContent = `${label}…`;
  try {
    M.scan = await api('/api/discover', json({ judge, limit: 24 }));
    $('scanWhen').textContent = M.scan.error || ago(M.scan.at);
    renderModels_();
  } catch (e) {
    $('scanWhen').textContent = e.message;
  } finally {
    M.busy = false;
    $('scanBtn').disabled = false; $('scanClaudeBtn').disabled = false;
  }
}

$('scanBtn').onclick = () => {
  // Judged by whatever local model is selected, so the profile stays here.
  const local = (S.models || []).map((m) => m.name);
  const chosen = isRemote($('mdSel').value) ? local[0] : $('mdSel').value;
  runScan(chosen || '');
};
// The paid-engine judge follows whichever hosted model is selected, so a Kimi
// subscription is usable everywhere a Claude one is.
function hostedJudge() {
  const chosen = $('mdSel').value;
  return isRemote(chosen) ? chosen : 'claude:sonnet';
}

function labelScanButton() {
  const j = hostedJudge();
  $('scanClaudeBtn').textContent =
    `Ask ${isKimi(j) ? 'Kimi' : 'Claude'} to judge`;
}

$('scanClaudeBtn').onclick = () => runScan(hostedJudge());
$('mdSel').addEventListener('change', labelScanButton);

$('modeBuild').onclick = () => setMode('build');
$('modeAsk').onclick = () => setMode('ask');
$('modeModels').onclick = () => setMode('models');
$('modeCosts').onclick = () => setMode('costs');
$('cRefresh').onclick = () => loadCosts();
$('cStart').onchange = $('cEnd').onchange = () => loadCosts();
document.querySelectorAll('#cBy button').forEach((b) => {
  b.onclick = () => {
    C.by = b.dataset.by;
    document.querySelectorAll('#cBy button').forEach((x) =>
      x.setAttribute('aria-pressed', String(x === b)));
    loadCosts();
  };
});
$('sendBtn').onclick = () => send();
$('regenBtn').onclick = () => send(true);
$('thinkTgl').onclick = () => {
  A.think = !A.think;
  $('thinkTgl').setAttribute('aria-pressed', String(A.think));
  $('askHint').textContent = A.think
    ? 'Reasoning on — slower, better on hard problems'
    : 'Enter sends · Shift+Enter newline';
};
$('toolTgl').onclick = () => {
  A.tools = !A.tools;
  $('toolTgl').setAttribute('aria-pressed', String(A.tools));
};
$('say').addEventListener('input', (e) => {
  e.target.style.height = 'auto';
  e.target.style.height = `${Math.min(e.target.scrollHeight, 190)}px`;
});
$('say').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});

(async function start() {
  await loadStatus();
  await loadWorkflows();
  await loadRuns();
  setInterval(loadStatus, 30000);
})();
