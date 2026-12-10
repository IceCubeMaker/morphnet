const Chat = (() => {
  let messages = [];
  let thinking = false;
  let showTrace = true;

  function fmtAcc(n) { return (n === undefined || n === null) ? "—" : n.toFixed(3); }

  function renderHeader(runId, bm) {
    const el = $("chatHeader");
    if (!el) return;
    if (!bm) {
      el.innerHTML = `<h2>Chat</h2><div class="small">Run: ${esc(runId)}</div>`;
      return;
    }
    el.innerHTML = `<h2>Chat</h2><div class="small">Run: ${esc(runId)} • Model: ${esc(bm.name)} • score ${fmtAcc(bm.mean_score)} • acc ${fmtAcc(bm.mean_acc)} • ${bm.elements} elements</div>`;
  }

  async function loadBestModel(runId) {
    try {
      const run = await api("GET", `/api/runs/${encodeURIComponent(runId)}`);
      renderHeader(runId, run.best_model);
    } catch (e) {
      renderHeader(runId, null);
    }
  }

  function renderTrace(steps) {
    if (!steps || !steps.length) return "";
    const rows = steps.map(s => {
      const cls = s.changed ? "trace-changed" : "trace-unchanged";
      return `<li class="${cls}"><div class="trace-row"><span class="trace-stage">${esc(s.stage)}</span><span class="trace-arrow">\u2192</span><span class="trace-strings"><code>${esc(s.before)}</code> \u2192 <code>${esc(s.after)}</code></span></div><div class="trace-rule small">${esc(s.rule)}${s.detail ? ` <span class="trace-detail">\u2022 ${esc(s.detail)}</span>` : ""}</div></li>`;
    }).join("");
    return `<details class="trace-wrap"><summary>Process (${steps.length} steps)</summary><ol class="trace-list">${rows}</ol></details>`;
  }

  function renderMessages() {
    const hist = $("chatHistory");
    if (!hist) return;
    hist.innerHTML = messages.map(m => {
      if (m.role === "user") {
        return `<div class="chat-bubble user"><div>${esc(m.text)}</div></div>`;
      }
      const meta = m.meta || {};
      const metaLine = `model: ${esc(meta.model || "?")} \u2022 ${meta.iterations || 0} loop${meta.iterations === 1 ? "" : "s"} \u2022 cost ${meta.cost || 0} \u2022 overall ${fmtAcc(meta.mean_score)} \u2022 acc ${fmtAcc(meta.mean_acc)}`;
      const trace = showTrace ? renderTrace(m.trace) : "";
      return `<div class="chat-bubble model"><div>${esc(m.text)}</div><div class="chat-meta small">${metaLine}</div>${trace}</div>`;
    }).join("");
    hist.scrollTop = hist.scrollHeight;
  }

  function setThinking(v) {
    thinking = v;
    const btn = $("csend");
    const inp = $("cinput");
    const th = $("cthinking");
    if (btn) btn.disabled = v;
    if (inp) inp.disabled = v;
    if (th) th.classList.toggle("hidden", !v);
  }

  function renderChat(m) {
    m.innerHTML = `<div class="chat-section">
      <div class="chat-header" id="chatHeader"><h2>Chat</h2></div>
      <div class="chat-toolbar row">
        <label>Run<select id="crun"></select></label>
        <button id="ctoggle" class="small">toggle trace</button>
        <button id="cclear" class="small danger">Clear chat</button>
      </div>
      <div id="chatHistory" class="chat-history"></div>
      <div class="chat-input-row">
        <textarea id="cinput" placeholder="Input..." rows="1"></textarea>
        <button id="csend" class="btn">Send</button>
      </div>
      <div id="cthinking" class="small hidden">thinking\u2026</div>
    </div>`;
    renderMessages();
    onMount(async () => {
      state.runs = await api("GET", "/api/runs");
      populateChatRuns();
    });
    $("csend").onclick = sendChat;
    $("cinput").onkeydown = e => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); }
    };
    $("cclear").onclick = () => { messages = []; renderMessages(); };
    $("ctoggle").onclick = () => { showTrace = !showTrace; renderMessages(); };
  }

  function populateChatRuns() {
    const s = $("crun");
    if (!s) return;
    s.innerHTML = state.runs.map(r => `<option value="${esc(r.id)}">${esc(r.id)} (gen ${r.generation})</option>`).join("");
    if (state.chatRun && state.runs.find(r => r.id === state.chatRun)) s.value = state.chatRun;
    loadBestModel(s.value);
    s.onchange = () => { state.chatRun = s.value; loadBestModel(s.value); };
  }

  async function sendChat() {
    const inputEl = $("cinput");
    const input = inputEl.value;
    if (!input || thinking) return;
    const runId = $("crun").value;
    messages.push({ role: "user", text: input });
    renderMessages();
    inputEl.value = "";
    setThinking(true);
    try {
      const r = await api("POST", "/api/chat", { run_id: runId, input });
      messages.push({
        role: "model",
        text: r.output,
        meta: {
          model: r.model,
          iterations: r.iterations,
          cost: r.cost,
          mean_score: r.mean_score,
          mean_acc: r.mean_acc,
        },
        trace: r.trace || [],
      });
    } catch (e) {
      messages.push({ role: "model", text: `Error: ${e.message}`, meta: {}, trace: [] });
    }
    setThinking(false);
    renderMessages();
  }

  return { renderChat };
})();

if (typeof window !== "undefined") {
  window.Chat = Chat;
}
