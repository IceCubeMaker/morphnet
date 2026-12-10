const $ = id => document.getElementById(id);
const tabs = ["Runs", "Problems", "Chat", "Queue"];
let state = { tab: "Runs", token: localStorage.getItem("morphnet_token") || "", poll: +(localStorage.getItem("morphnet_poll") || 5), runs: [], jobs: [], problems: [] };
let timers = [];

async function api(method, path, body) {
  const opts = { method, headers: { "Accept": "application/json" } };
  if (state.token) opts.headers["X-Token"] = state.token;
  if (body) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  const url = path + (path.includes("?") ? "&" : "?") + "_=" + Date.now();
  try {
    const r = await fetch(url, opts);
    if (!r.ok) {
      let msg = r.status + " " + r.statusText;
      try { const j = await r.json(); if (j.error) msg = j.error; } catch {}
      throw new Error(msg);
    }
    setBanner(null);
    return r.json();
  } catch (e) { setBanner(e.message); throw e; }
}
function setBanner(msg) { $("banner").textContent = msg || ""; $("banner").classList.toggle("hidden", !msg); }
function fmtAge(t) { if (!t) return "-"; const s = Math.floor((Date.now() / 1000 - t)); if (s < 60) return s + "s"; if (s < 3600) return Math.floor(s / 60) + "m"; return Math.floor(s / 3600) + "h"; }
function esc(s) { return (s || "").toString().replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c])); }
function clearTimers() { timers.forEach(clearInterval); timers = []; }
function onMount(fn) { fn(); const t = setInterval(fn, state.poll * 1000); timers.push(t); }

function renderTabs() {
  $("tabs").innerHTML = tabs.map(t => `<button class="${state.tab === t ? "active" : ""}" data-tab="${t}">${t}</button>`).join("");
  $("tabs").querySelectorAll("button").forEach(b => b.onclick = () => { state.tab = b.dataset.tab; render(); });
}

function render() {
  clearTimers();
  renderTabs();
  const m = $("main");
  if (state.tab === "Runs") renderRuns(m);
  else if (state.tab === "Problems") renderProblems(m);
  else if (state.tab === "Chat") renderChat(m);
  else renderQueue(m);
}

function renderRuns(m) {
  m.innerHTML = `<div class="section"><h2>Runs</h2><div id="runsList"></div></div>`;
  onMount(async () => { state.runs = await api("GET", "/api/runs"); showRuns(); });
}
function showRuns() {
  const el = $("runsList");
  if (!state.runs.length) { el.innerHTML = "<p class=\"small\">No runs yet.</p>"; return; }
  el.innerHTML = `<table><tr><th>id</th><th>gen</th><th>solved</th><th>best</th><th>updated</th><th></th></tr>` +
    state.runs.map(r => `<tr><td>${esc(r.id)}</td><td>${r.generation}</td><td>${r.solved}/${r.problems}</td><td>${r.best_score.toFixed(3)}</td><td>${esc(r.updated.slice(0, 19).replace("T", " "))}</td><td><button class="btn" data-id="${esc(r.id)}">Open</button></td></tr>`).join("") + `</table>`;
  el.querySelectorAll("button").forEach(b => b.onclick = () => openRun(b.dataset.id));
}
async function openRun(id) {
  const run = await api("GET", `/api/runs/${encodeURIComponent(id)}`);
  const m = $("main");
  const champs = (run.champions && run.champions.champions) ? Object.entries(run.champions.champions) : [];
  const probMap = Object.fromEntries((run.problems || []).map(p => [p.id, p]));
  const chRows = champs.map(([pid, n]) => {
    const pr = probMap[pid];
    const task = pr ? `${esc(pr.input)} → ${esc(pr.output)}` : esc(pid);
    return `<tr><td>${task}</td><td>${esc(n.network && n.network.name)}</td><td>${n.accuracy.toFixed(3)}</td><td>${n.cost}</td><td>${n.loops}</td><td>${n.network ? "—" : "—"}</td></tr>`;
  }).join("");
  const groups = (run.champions && run.champions.groups) ? Object.values(run.champions.groups) : [];
  const gRows = groups.map(g => `<tr><td>${esc(g.problem_id)}</td><td>${g.members ? g.members.length : 0}</td><td>${g.accuracy.toFixed(3)}</td><td>${g.cost}</td><td>${g.loops}</td></tr>`).join("");
  m.innerHTML = `<div class="section">
    <div class="row"><button id="backRuns" class="btn">Back</button><h2>Run ${esc(id)}</h2></div>
    <div class="card"><h3>Overview</h3><p class="small">Generation ${run.meta.generation} • ${run.problems.length} problems • emergent ${(run.emergent && run.emergent.champions ? Object.keys(run.emergent.champions).length : 0)}</p></div>
    <div class="card"><h3>Champions</h3><table><tr><th>task</th><th>model</th><th>acc</th><th>cost</th><th>loops</th><th>elements</th></tr>${chRows || "<tr><td colspan=6 class=small>No champions</td></tr>"}</table></div>
    <div class="card"><h3>Group champions</h3><table><tr><th>group</th><th>size</th><th>acc</th><th>cost</th><th>loops</th></tr>${gRows || "<tr><td colspan=5 class=small>No groups</td></tr>"}</table></div>
    <div class="card"><h3>Actions</h3>
      <div class="row">
        <button id="trainMore" class="btn2">Train more</button>
        <button id="delRun" class="danger">Delete run</button>
        <button id="chatRun" class="btn">Chat with this run</button>
      </div>
      <form id="trainForm" class="hidden">
        <div class="row">
          <label>generations<input id="tgen" type="number" value="5" min="1"></label>
          <label>population<input id="tpop" type="number" value="40" min="2"></label>
          <label>speed<input id="tspd" type="number" value="1" step="0.1" min="0.1"></label>
          <label>max_iters<input id="titers" type="number" value="3" min="1"></label>
          <button class="btn2" type="submit">Queue job</button>
        </div>
      </form>
    </div>
  </div>`;
  $("backRuns").onclick = render;
  $("trainMore").onclick = () => $("trainForm").classList.toggle("hidden");
  $("delRun").onclick = async () => { if (confirm("Delete this run?")) { await api("DELETE", `/api/runs/${encodeURIComponent(id)}`); render(); } };
  $("chatRun").onclick = () => { state.tab = "Chat"; state.chatRun = id; render(); };
  $("trainForm").onsubmit = async e => {
    e.preventDefault();
    await api("POST", "/api/jobs", { run_id: id, generations: +$("tgen").value, population: +$("tpop").value, speed: +$("tspd").value, max_iters: +$("titers").value });
    alert("Job queued"); $("trainForm").classList.add("hidden");
  };
}

function renderProblems(m) {
  m.innerHTML = `<div class="section"><h2>Problems</h2>
    <div class="row"><select id="pfile"></select><span id="pcount" class="small"></span></div>
    <div id="plist"></div>
    <div class="card"><h3>Add problem</h3><form id="padd"><div class="row">
      <label>input<textarea id="pinp"></textarea></label>
      <label>output<textarea id="pout"></textarea></label>
      <button class="btn2" type="submit">Add</button>
    </div></form></div>
  </div>`;
  onMount(async () => { state.problems = await api("GET", "/api/problems"); populateFileSelect(); });
  $("pfile").onchange = () => loadProblemFile($("pfile").value);
  $("padd").onsubmit = async e => {
    e.preventDefault();
    const file = $("pfile").value;
    await api("POST", `/api/problems/${encodeURIComponent(file)}`, { input: $("pinp").value, output: $("pout").value });
    $("pinp").value = ""; $("pout").value = "";
    loadProblemFile(file);
    state.problems = await api("GET", "/api/problems"); populateFileSelect();
  };
}
function populateFileSelect() {
  const s = $("pfile");
  const cur = s.value;
  s.innerHTML = state.problems.map(p => `<option value="${esc(p.file)}">${esc(p.file)} (${p.count})</option>`).join("");
  if (cur) s.value = cur;
  loadProblemFile(s.value);
}
async function loadProblemFile(file) {
  if (!file) { $("plist").innerHTML = ""; $("pcount").textContent = ""; return; }
  const data = await api("GET", `/api/problems/${encodeURIComponent(file)}`);
  $("pcount").textContent = `${data.problems.length} problems`;
  $("plist").innerHTML = `<table><tr><th>id</th><th>input → output</th><th></th></tr>` +
    data.problems.map(p => `<tr><td class="small">${esc(p.id)}</td><td>${esc(p.input)} → ${esc(p.output)}</td><td><button class="danger small" data-id="${esc(p.id)}">del</button></td></tr>`).join("") + `</table>`;
  $("plist").querySelectorAll("button").forEach(b => b.onclick = async () => {
    if (confirm("Delete this problem?")) {
      await api("DELETE", `/api/problems/${encodeURIComponent(file)}/${encodeURIComponent(b.dataset.id)}`);
      loadProblemFile(file);
      state.problems = await api("GET", "/api/problems"); populateFileSelect();
    }
  });
}

function renderChat(m) {
  if (typeof Chat !== "undefined" && Chat.renderChat) {
    Chat.renderChat(m);
  } else {
    m.innerHTML = `<div class="section"><h2>Chat</h2><p class="small">Loading chat…</p></div>`;
  }
}

function renderQueue(m) {
  m.innerHTML = `<div class="section"><h2>Queue</h2><div id="qlist"></div></div>`;
  onMount(async () => { state.jobs = await api("GET", "/api/jobs"); showJobs(); });
}
function showJobs() {
  const el = $("qlist");
  if (!state.jobs.length) { el.innerHTML = "<p class=small>No jobs.</p>"; return; }
  el.innerHTML = `<table><tr><th>id</th><th>run</th><th>params</th><th>age</th><th>status</th></tr>` +
    state.jobs.map(j => `<tr><td class="small">${esc(j.id.slice(0, 8))}</td><td>${esc(j.run_id)}</td><td class="small">g${j.params.generations} p${j.params.population} s${j.params.speed} i${j.params.max_iters}</td><td>${fmtAge(j.created)}</td><td><span class="chip ${j.status}">${j.status}</span></td></tr>`).join("") + `</table>`;
}

$("settingsBtn").onclick = () => { $("settings").classList.toggle("hidden"); $("tokenInput").value = state.token; $("pollInput").value = state.poll; };
$("saveSettings").onclick = () => {
  state.token = $("tokenInput").value;
  state.poll = Math.max(1, +$("pollInput").value || 5);
  localStorage.setItem("morphnet_token", state.token);
  localStorage.setItem("morphnet_poll", state.poll);
  $("settings").classList.add("hidden");
  render();
};
render();
