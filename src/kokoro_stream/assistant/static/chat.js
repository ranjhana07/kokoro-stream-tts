"use strict";

// The docs chat page (/chat): status chips, sources and knowledge base around the shared
// streaming chat in app.js. Latency is recorded at /metrics, not shown to readers.
(function () {
  const { api, escapeHtml, describeEngine, describeModel, setChip } = window.OA;
  const $ = (id) => document.getElementById(id);
  const els = {
    kbSummary: $("kb-summary"), kbFiles: $("kb-files"), reindex: $("reindex"),
    chipLlm: $("chip-llm"), chipEngine: $("chip-engine"), chipDocs: $("chip-docs"),
  };
  let config = null;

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
    // Links like /chat?q=How+do+I+deploy%3F open the chat with that question asked, which is handy
    // in an onboarding checklist. Browsers may keep audio muted until the first click on the page.
    const preset = new URLSearchParams(window.location.search).get("q");
    if (preset) chat.ask(preset);
  });
})();
