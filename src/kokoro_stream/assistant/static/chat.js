"use strict";

// The docs chat page (/chat): status chips, latency waterfall, trend and knowledge base around the
// shared streaming chat in app.js.
(function () {
  const { api, escapeHtml, formatMs, describeEngine, describeModel, setChip, DEVICE_LABELS } = window.OA;
  const $ = (id) => document.getElementById(id);
  const els = {
    waterfall: $("waterfall"), stats: $("stats"), turnCount: $("turn-count"),
    kbSummary: $("kb-summary"), kbFiles: $("kb-files"), reindex: $("reindex"),
    chipLlm: $("chip-llm"), chipEngine: $("chip-engine"), chipDocs: $("chip-docs"),
    trendChart: $("trend-chart"), trendCount: $("trend-count"), trendSummary: $("trend-summary"),
  };
  let config = null;

  const STAGE_LABELS = {
    retrieval: "Retrieval",
    llm_first_token: "LLM first token",
    first_piece: "First phrase ready",
    first_audio: "First audio sent",
    client_first_audio: "First audio heard",
    total: "Answer complete",
  };

  // Sources: this app's docs, or any project analyzed in the portal. The choice is kept per
  // browser and can be linked with /chat?project=<id>.
  const SOURCE_KEY = "chat-source";
  let source = new URLSearchParams(location.search).get("project") ?? localStorage.getItem(SOURCE_KEY) ?? "";
  let sourceTitle = "";

  const chat = new window.OA.ChatSession(
    {
      messages: $("messages"), empty: $("empty"), form: $("composer"), question: $("question"),
      send: $("send"), mic: $("mic"), voice: $("voice"), speed: $("speed"), speedValue: $("speed-value"),
      speak: $("speak"), clear: $("clear"),
    },
    {
      endpoint: () => (source ? `/v1/projects/${encodeURIComponent(source)}/ask` : "/v1/assistant/ask"),
      onMetrics: (metrics, clientFirstAudio) => renderWaterfall(metrics, clientFirstAudio),
      onTurnEnd: () => loadStats(),
    }
  );

  async function loadConfig() {
    let response;
    try {
      response = await api("/v1/assistant/config");
    } catch (_) {
      setChip(els.chipLlm, { text: "server unreachable", kind: "warn", title: "The page could not reach the assistant service. Is it running?" });
      return;
    }
    if (!response.ok) {
      const why = response.status === 401 ? "an API key is needed" : `HTTP ${response.status}`;
      setChip(els.chipLlm, { text: "assistant unavailable", kind: "warn", title: `The configuration request failed: ${why}. Reload to try again.` });
      return;
    }
    config = await response.json();
    setChip(els.chipLlm, describeModel(config));
    setChip(els.chipEngine, describeEngine(config));
    chat.setVoices(config.voices, config.default_voice);
    $("question").maxLength = config.max_question_chars;
    renderKnowledge(config.knowledge);
  }

  function renderKnowledge(kb) {
    setChip(els.chipDocs, {
      text: `${kb.files.length} docs · ${kb.passages} passages`,
      kind: "",
      title: kb.files.length ? `Answers are grounded in ${kb.passages} passages from ${kb.files.length} files` : "No documents are indexed",
    });
    els.kbSummary.textContent = kb.files.length
      ? `${kb.passages} passages from ${kb.files.length} files, indexed in ${kb.build_ms} ms.`
      : `No documents found. Set ASSISTANT_DOCS to your docs folder (looked in: ${kb.entries.join(", ")}).`;
    els.kbFiles.innerHTML = kb.files.map((f) => `<li title="${escapeHtml(f)}">${escapeHtml(f)}</li>`).join("");
  }

  async function loadStats() {
    let stats;
    try {
      const response = await api("/v1/assistant/stats");
      if (!response.ok) return;
      stats = await response.json();
    } catch (_) {
      return;
    }
    els.turnCount.textContent = stats.turns ? `${stats.turns} answer${stats.turns === 1 ? "" : "s"}` : "";
    const rows = ["retrieval", "llm_first_token", "first_audio", "client_first_audio", "total"];
    els.stats.querySelector("tbody").innerHTML = stats.turns
      ? rows
          .map((stage) => {
            const s = stats.stages[stage];
            const key = stage === "client_first_audio" ? ' class="key"' : "";
            return `<tr${key}><td>${STAGE_LABELS[stage]}</td><td>${formatMs(s.p50)}</td><td>${formatMs(s.p95)}</td></tr>`;
          })
          .join("")
      : `<tr><td colspan="3" class="muted">No answers yet.</td></tr>`;
    renderTrend(stats.recent || []);
  }

  // A small line chart of "first audio heard" over recent answers (oldest left, newest right).
  function renderTrend(recent) {
    const values = recent
      .map((turn) => turn.client_first_audio_ms)
      .filter((v) => typeof v === "number")
      .slice(0, 20)
      .reverse();
    els.trendCount.textContent = values.length ? `· last ${values.length} answer${values.length === 1 ? "" : "s"}` : "";
    if (!values.length) {
      els.trendChart.innerHTML = `<p class="muted">No answers heard in a browser yet.</p>`;
      els.trendSummary.textContent = "";
      return;
    }
    const width = 300, height = 70, left = 40, right = 8, top = 8, bottom = 8;
    const max = Math.max(...values);
    const min = Math.min(...values);
    const yMax = max > 0 ? max * 1.1 : 1;
    const x = (i) => (values.length === 1 ? (left + width - right) / 2 : left + (i * (width - left - right)) / (values.length - 1));
    const y = (v) => top + (1 - v / yMax) * (height - top - bottom);
    const points = values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    const area = values.length > 1 ? `${x(0).toFixed(1)},${y(0)} ${points} ${x(values.length - 1).toFixed(1)},${y(0)}` : "";
    const last = values[values.length - 1];
    const sorted = [...values].sort((a, b) => a - b);
    const median = sorted[Math.ceil(sorted.length / 2) - 1];
    const label = `First audio heard over the last ${values.length} answers: from ${formatMs(min)} to ${formatMs(max)}, median ${formatMs(median)}, latest ${formatMs(last)}.`;
    els.trendChart.innerHTML = `<svg class="spark" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeHtml(label)}" preserveAspectRatio="none">
        ${area ? `<polygon class="area" points="${area}"/>` : ""}
        <line class="axis" x1="${left}" y1="${y(0)}" x2="${width - right}" y2="${y(0)}"/>
        <line class="grid" x1="${left}" y1="${y(max)}" x2="${width - right}" y2="${y(max)}"/>
        <text x="${left - 6}" y="${y(max) + 3}" text-anchor="end">${escapeHtml(formatMs(max))}</text>
        <text x="${left - 6}" y="${y(0)}" text-anchor="end">0</text>
        ${values.length > 1 ? `<polyline class="line" points="${points}"/>` : ""}
        ${values.map((v, i) => `<circle class="dot${i === values.length - 1 ? " last" : ""}" cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="${i === values.length - 1 ? 3.5 : 2}"><title>${escapeHtml(formatMs(v))}</title></circle>`).join("")}
      </svg>`;
    els.trendSummary.innerHTML = `latest <strong>${formatMs(last)}</strong> · median ${formatMs(median)} · best ${formatMs(min)}`;
  }

  function renderWaterfall(metrics, clientFirstAudio) {
    const stages = [
      ["retrieval", metrics.retrieval_ms, ""],
      ["llm_first_token", metrics.llm_first_token_ms, ""],
      ["first_piece", metrics.first_piece_ms, ""],
      ["first_audio", metrics.first_audio_ms, "key"],
      ["client_first_audio", clientFirstAudio, "heard"],
      ["total", metrics.total_ms, ""],
    ];
    const max = Math.max(1, ...stages.map(([, v]) => v || 0));
    const rows = stages
      .map(([stage, value, cls]) => {
        const width = value === null || value === undefined ? 0 : Math.max(0.5, (value / max) * 100);
        return `<div class="wf-row ${cls}">
          <span class="wf-label">${STAGE_LABELS[stage]}</span>
          <span class="wf-track" aria-hidden="true"><span class="wf-bar" style="width:${width}%"></span></span>
          <span class="wf-value">${formatMs(value)}</span>
        </div>`;
      })
      .join("");
    const source = metrics.llm === "extractive" ? "offline extractive answer" : `${metrics.model} (${metrics.llm})`;
    const engine = config ? ` · voice on ${DEVICE_LABELS[config.engine_device] || config.engine_device}` : "";
    const heard = clientFirstAudio === null ? "Nothing was played in this browser for this answer." : "“Heard” is measured in this browser and includes the network.";
    els.waterfall.innerHTML = `${rows}<p class="wf-note">${escapeHtml(source)}${escapeHtml(engine)} · ${metrics.audio_seconds}s of audio. ${heard}</p>`;
  }

  $("suggestions").addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (button) chat.ask(button.textContent);
  });

  els.reindex.addEventListener("click", async () => {
    els.reindex.disabled = true;
    els.reindex.textContent = "Indexing…";
    try {
      const response = await api("/v1/assistant/reindex", { method: "POST" });
      if (response.ok) renderKnowledge(await response.json());
      else els.kbSummary.textContent = `Reindex failed (HTTP ${response.status}).`;
    } catch (_) {
      els.kbSummary.textContent = "Reindex failed: the service could not be reached.";
    } finally {
      els.reindex.disabled = false;
      els.reindex.textContent = "Reindex";
    }
  });

  const APP_SUGGESTIONS = [
    "How do I run the service locally?",
    "How does streaming keep the first audio fast?",
    "How do the async jobs work?",
    "What do the benchmarks show?",
  ];
  const PROJECT_SUGGESTIONS = [
    "What does this project do, in two sentences?",
    "How do I get it running?",
    "What are the main components?",
    "What are the biggest risks?",
  ];

  // Point the chat at the chosen source: a new conversation, since earlier answers came from
  // another document, and a placeholder and suggestions that say what is being asked about.
  function applySource(startOver) {
    if (source) localStorage.setItem(SOURCE_KEY, source);
    else localStorage.removeItem(SOURCE_KEY);
    const question = $("question");
    question.placeholder = source ? `Ask about ${sourceTitle}…` : "Ask about the project…";
    question.dataset.firstPlaceholder = question.placeholder;
    $("empty-title").textContent = source ? `Ask about ${sourceTitle}` : "New to the project?";
    const suggestions = source ? PROJECT_SUGGESTIONS : APP_SUGGESTIONS;
    $("suggestions").innerHTML = suggestions.map((text) => `<button type="button">${escapeHtml(text)}</button>`).join("");
    if (startOver) chat.reset();
  }

  async function loadSources() {
    const select = $("source");
    let projects = [];
    try {
      const response = await api("/v1/projects");
      if (response.ok) projects = (await response.json()).projects || [];
    } catch (_) {
      // The app's own docs stay available.
    }
    select.innerHTML = `<option value="">This app's own docs</option>${projects
      .map((p) => `<option value="${escapeHtml(p.project_id)}">${escapeHtml(p.title)}</option>`)
      .join("")}`;
    const chosen = projects.find((p) => p.project_id === source);
    if (!chosen) source = "";
    sourceTitle = chosen ? chosen.title : "";
    select.value = source;
    applySource(false);
  }

  $("source").addEventListener("change", (event) => {
    source = event.target.value;
    sourceTitle = source ? event.target.selectedOptions[0].textContent : "";
    applySource(true);
    $("question").focus();
  });

  loadSources();
  loadConfig().then(() => {
    loadStats();
    // Links like /chat?q=How+do+I+deploy%3F open the chat with that question asked, which is handy
    // in an onboarding checklist. Browsers may keep audio muted until the first click on the page.
    const preset = new URLSearchParams(window.location.search).get("q");
    if (preset) chat.ask(preset);
  });
})();
