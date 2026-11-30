"use strict";

// The onboarding portal (/): paste a project document, get a streamed briefing, an architecture
// diagram and a project-scoped voice chat. Hash routes: #/, #/analyze, #/project/<id>[/diagram|/ask].
(function () {
  const OA = window.OA;
  const { api, errorText, readNdjson, escapeHtml, formatSeconds, player, announce } = OA;
  const $ = (id) => document.getElementById(id);

  // A clearly fictional document for demos ("Try a sample").
  const SAMPLE_DOC = `# Tidewater: shipment tracking platform

> Fictional sample document for trying the Onboarding Assistant. The company, people and systems are invented.

## Overview

Tidewater is the internal platform that tracks every parcel the Example Freight Co. operations team moves between its depots and customers. Dispatchers use the Ops web app to plan routes and answer customer questions; drivers use the Driver mobile app to scan parcels and capture proof of delivery (POD). Tidewater replaced a set of spreadsheets and a nightly batch job in 2023, and today it handles about 180,000 tracking events a day.

## Goals

- Show the live status of every shipment within 30 seconds of a carrier or driver event.
- Predict an estimated time of arrival (ETA) for each open shipment and keep it fresh.
- Notify customers by SMS or email when a shipment is out for delivery, delayed or delivered.
- Keep a full, auditable history of every status change for at least seven years.

## Architecture

All traffic from the Ops web app and the Driver mobile app goes through the API gateway, which handles authentication (OAuth 2 with the company identity provider) and rate limiting. The gateway routes /v1/* requests to the Shipments API, a Go service that owns shipments, stops and manifests.

Partner carriers do not call us directly. Their status webhooks land on a small relay that writes each event to the carrier-events topic in Kafka. The Event ingester, a pool of Go workers, consumes that topic, normalizes the event, and upserts it into the Postgres database. When a status changes in a way the customer should hear about, the ingester publishes a message for the Notification service, which sends SMS and email through an external messaging provider and pushes updates to the Driver mobile app.

The Shipments API keeps hot lookups (shipment by tracking number, depot opening hours) in Redis with a five-minute TTL. Drivers upload POD photos straight to an object storage bucket using signed URLs issued by the Shipments API, so the photos never pass through our services.

ETAs come from the ETA model, a Python service that serves a gradient-boosted model trained on 18 months of delivery history. The Shipments API calls it whenever a stop changes; the model reads recent history from Postgres.

## Tech stack

- Go 1.22 for the Shipments API, the Event ingester and the Notification service
- Python 3.11 with LightGBM and FastAPI for the ETA model
- TypeScript and React for the Ops web app; React Native for the Driver mobile app
- Postgres 15, Redis 7, Kafka 3.6, S3-compatible object storage
- Kubernetes on the company cloud account, deployed with Argo CD; Terraform for infrastructure

## Data

Postgres holds shipments, stops, manifests and the append-only events table. Events are partitioned by month; partitions older than 13 months move to cold storage each quarter. Personally identifiable information (names, phone numbers, addresses) lives only in the customers table and is encrypted at rest. POD photos are kept for 18 months.

## Local setup

1. Install Docker Desktop, Go 1.22, Node 20 and Python 3.11.
2. Clone the tidewater monorepo and run \`make bootstrap\`; it starts Postgres, Redis and a single-node Kafka in Docker and loads seed data.
3. Run \`make dev\` to start the Shipments API on port 8080 and the Ops web app on port 5173.
4. Sign in with the seeded dispatcher account (dispatcher@example.test, password in the README of the monorepo).
5. To work on ETAs, run \`make eta\`; the first run downloads a 40 MB model snapshot.

## How we work

Work is tracked on the Tidewater board. Every change goes through a pull request with one approving review and a green CI run (unit tests, lint and a contract test against the gateway). We deploy to staging automatically on merge and to production twice a week, on Tuesday and Thursday mornings, after the on-call engineer checks the staging dashboards. Incidents follow the company runbook; the on-call rotation is weekly.

## Glossary

- POD: proof of delivery, a photo and signature captured by the driver at the door.
- Manifest: the ordered list of stops a driver will make in one run.
- Carrier event: a status update from a partner carrier, such as "arrived at hub".
- ETA: estimated time of arrival, predicted per stop by the ETA model.
- Depot: a physical site where parcels are sorted and loaded onto vans.

## Known risks

- The relay that receives carrier webhooks is a single instance; if it restarts, carriers retry, but some send events only once.
- The ETA model has not been retrained since spring and drifts during peak season.
- Notification costs grow with SMS volume; there is no per-customer rate limit yet.

## Your first week

- Get access to the monorepo, the Tidewater board and the staging cluster (ask in #tidewater-help).
- Run the platform locally and follow one shipment from a scanned parcel to a delivered notification.
- Read the last three incident reviews in the wiki.
- Pair with the on-call engineer for one deploy.
- Pick a starter ticket labeled good-first-issue.

## Who to ask

Priya (tech lead) for architecture questions, Tomasz for anything Kafka or ingestion, and Ana for the ETA model. These are fictional people.`;
  window.OA_SAMPLE_DOC = SAMPLE_DOC;

  // Same titles as the server's briefing "start" event; used when a stored briefing is reopened,
  // because GET /v1/projects/<id> returns the section texts without titles.
  const SECTION_TITLES = {
    summary: "In one minute",
    purpose: "Goals and scope",
    architecture: "Architecture and components",
    tech_stack: "Tech stack",
    data: "Data and integrations",
    setup: "Getting started",
    workflow: "Team and process",
    glossary: "Glossary",
    risks: "Risks and open questions",
    first_week: "Your first week",
  };
  const SECTION_ORDER = Object.keys(SECTION_TITLES);
  const TEXT_FILES = /\.(md|markdown|txt|rst)$/i;
  const BINARY_FILES = /\.(pdf|docx)$/i;

  const state = {
    config: null,
    project: null, // summary + briefing + diagram of the open project
    sections: [], // [{key, title, text, state, ms}]
    briefingController: null,
    briefingMetrics: null,
    diagram: null, // diagram controller
    diagramLoading: false,
    attachedFile: null,
    listen: null,
  };

  // -------------------------------------------------------------------------
  // Config and site chrome
  // -------------------------------------------------------------------------
  function isLocal(llm) {
    return llm !== "claude";
  }

  function modelChip(llm, model, local) {
    if (llm === "extractive") {
      // Why the model wasn't found (from the server), e.g. "Ollama did not answer at ...".
      const reason = state.config?.offline_reason;
      return {
        text: "Offline mode · quoting the document",
        kind: "warn",
        title: `No language model is available, so sections quote the most relevant passages.${reason ? ` Reason: ${reason}.` : ""} The app keeps checking and switches by itself once Ollama answers.`,
      };
    }
    if (local ?? isLocal(llm)) return { text: `${model} · runs locally`, kind: "local", title: `Analyzed by ${model} on this machine. The document does not leave it.` };
    return { text: `${model} · Anthropic`, kind: "remote", title: `The document is sent to ${model} (Anthropic) for analysis.` };
  }

  async function loadConfig() {
    try {
      const response = await api("/v1/assistant/config");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      state.config = await response.json();
    } catch (_) {
      $("privacy").textContent = "The assistant service is not reachable. Check that it is running, then reload.";
      $("privacy").className = "privacy warn";
      return;
    }
    const c = state.config;
    const company = c.company_name || "Your Company";
    $("company-name").textContent = company;
    $("footer-company").textContent = company;
    document.title = `${company} · Onboarding Assistant`;
    const privacy = $("privacy");
    // Projects may use a different model from the docs chat; the server says which, and whether it is local.
    const pl = c.project_llm || { llm: c.llm, model: c.model, local: isLocal(c.llm) };
    if (pl.llm === "extractive") {
      privacy.innerHTML = `<strong>Stays on this machine.</strong> No language model is configured, so the briefing quotes the document directly.`;
      privacy.className = "privacy local";
    } else if (pl.local) {
      privacy.innerHTML = `<strong>Stays on this machine:</strong> analyzed by ${escapeHtml(pl.model)} running locally.`;
      privacy.className = "privacy local";
    } else {
      privacy.innerHTML = `<strong>Sent to ${escapeHtml(pl.model)} (Anthropic)</strong> for analysis. Don't paste secrets or customer data.`;
      privacy.className = "privacy remote";
    }
    const engine = OA.describeEngine(c);
    OA.setChip($("engine-chip"), engine);
    projectChat.setVoices(c.voices || [], c.default_voice);
    updateCount();
  }

  function toast(message, kind = "") {
    const node = $("toast");
    node.textContent = message;
    node.className = `toast show ${kind}`;
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => { node.className = "toast"; }, 3200);
  }

  function formatNumber(n) {
    return Number(n || 0).toLocaleString();
  }

  function timeAgo(value) {
    if (!value) return "";
    const date = typeof value === "number" ? new Date(value * (value < 1e12 ? 1000 : 1)) : new Date(value);
    const seconds = (Date.now() - date.getTime()) / 1000;
    if (!Number.isFinite(seconds)) return "";
    if (seconds < 60) return "just now";
    if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`;
    if (seconds < 86400) return `${Math.round(seconds / 3600)} h ago`;
    return `${Math.round(seconds / 86400)} days ago`;
  }

  // -------------------------------------------------------------------------
  // Analyze form
  // -------------------------------------------------------------------------
  const docText = $("doc-text");

  function updateCount() {
    const max = state.config?.max_doc_chars;
    const n = docText.value.length;
    const count = $("char-count");
    if (state.attachedFile) {
      count.textContent = `${state.attachedFile.name} · ${(state.attachedFile.size / 1024).toFixed(0)} KB`;
      count.classList.remove("over");
    } else {
      count.textContent = max ? `${formatNumber(n)} / ${formatNumber(max)} characters` : `${formatNumber(n)} characters`;
      count.classList.toggle("over", Boolean(max && n > max));
    }
    $("analyze-btn").disabled = !state.attachedFile && !docText.value.trim();
  }

  function showFormError(message) {
    const node = $("form-error");
    node.textContent = message;
    node.hidden = !message;
  }

  function attachFile(file) {
    showFormError("");
    if (TEXT_FILES.test(file.name)) {
      const reader = new FileReader();
      reader.onload = () => {
        clearAttachment();
        docText.value = String(reader.result || "");
        if (!$("doc-title").value) $("doc-title").value = file.name.replace(/\.[^.]+$/, "").replace(/[-_]+/g, " ");
        updateCount();
        toast(`Loaded ${file.name}`);
      };
      reader.onerror = () => showFormError(`Could not read ${file.name}.`);
      reader.readAsText(file);
    } else if (BINARY_FILES.test(file.name)) {
      state.attachedFile = file;
      $("attachment-name").textContent = file.name;
      $("attachment").hidden = false;
      docText.disabled = true;
      docText.placeholder = "The attached file will be read on the server.";
      if (!$("doc-title").value) $("doc-title").value = file.name.replace(/\.[^.]+$/, "").replace(/[-_]+/g, " ");
      updateCount();
    } else {
      showFormError(`${file.name} is not a supported file. Use .md, .txt, .rst, .pdf or .docx.`);
    }
  }

  function clearAttachment() {
    state.attachedFile = null;
    $("attachment").hidden = true;
    $("file-input").value = "";
    docText.disabled = false;
    docText.placeholder = docText.dataset.placeholder;
    updateCount();
  }

  async function submitDoc(event) {
    event.preventDefault();
    // This click is what lets the browser play sound, so the summary can be spoken as it arrives.
    if (speakSummaryEnabled()) player.unlock();
    showFormError("");
    const title = $("doc-title").value.trim();
    const max = state.config?.max_doc_chars;
    if (!state.attachedFile) {
      if (!docText.value.trim()) return showFormError("Paste a document or choose a file first.");
      if (max && docText.value.length > max) {
        return showFormError(`This document has ${formatNumber(docText.value.length)} characters; the limit is ${formatNumber(max)}. Split it or paste the most relevant part.`);
      }
    }
    const button = $("analyze-btn");
    button.disabled = true;
    button.textContent = "Reading the document…";
    try {
      let response;
      if (state.attachedFile) {
        const form = new FormData();
        form.append("file", state.attachedFile);
        if (title) form.append("title", title);
        response = await api("/v1/projects", { method: "POST", body: form });
      } else {
        response = await api("/v1/projects", { method: "POST", body: JSON.stringify({ title: title || undefined, text: docText.value }) });
      }
      if (!response.ok) {
        const message = await errorText(response, "");
        if (response.status === 413) showFormError(message || `The document is too long${max ? ` (limit ${formatNumber(max)} characters)` : ""}.`);
        else if (response.status === 415) showFormError(message || "The server cannot read this file type. Paste the text instead.");
        else if (response.status === 400) showFormError(message || "The document is empty.");
        else if (response.status === 404) showFormError("This server does not support project analysis yet. Update the service and try again.");
        else showFormError(message || `The upload failed (HTTP ${response.status}).`);
        return;
      }
      const project = await response.json();
      docText.value = "";
      $("doc-title").value = "";
      clearAttachment();
      location.hash = `#/project/${encodeURIComponent(project.project_id)}`;
    } catch (error) {
      showFormError(`Could not reach the service: ${error.message}.`);
    } finally {
      button.textContent = "Analyze project";
      updateCount();
    }
  }

  // -------------------------------------------------------------------------
  // Recent projects
  // -------------------------------------------------------------------------
  async function loadProjects() {
    const list = $("recent-list");
    let data;
    try {
      const response = await api("/v1/projects");
      if (!response.ok) {
        list.innerHTML = `<li class="recent-empty">${response.status === 404 ? "Project analysis is not available on this server yet." : `Could not load projects (HTTP ${response.status}).`}</li>`;
        return;
      }
      data = await response.json();
    } catch (_) {
      list.innerHTML = `<li class="recent-empty">Could not reach the service.</li>`;
      return;
    }
    const projects = data.projects || [];
    $("recent-count").textContent = projects.length ? String(projects.length) : "";
    if (!projects.length) {
      list.innerHTML = `<li class="recent-empty">Projects you analyze appear here. Not sure where to start? <button type="button" class="link" data-action="sample">Load the sample document</button>.</li>`;
      return;
    }
    list.innerHTML = projects
      .map((p) => `<li class="recent-item" data-id="${escapeHtml(p.project_id)}">
          <a class="recent-title" href="#/project/${encodeURIComponent(p.project_id)}">${escapeHtml(p.title)}</a>
          <div class="recent-meta">${formatNumber(p.words)} words · ${p.reading_minutes} min read${p.created_at ? ` · ${timeAgo(p.created_at)}` : ""}</div>
          <div class="recent-flags">
            <span class="flag ${p.has_briefing ? "on" : ""}">${p.has_briefing ? "Briefing ready" : "No briefing yet"}</span>
            ${p.has_diagram ? `<span class="flag on">Diagram</span>` : ""}
          </div>
          <div class="recent-actions">
            <button type="button" class="btn quiet small" data-action="delete" aria-label="Delete ${escapeHtml(p.title)}">Delete</button>
          </div>
        </li>`)
      .join("");
  }

  async function onRecentClick(event) {
    const button = event.target.closest("button[data-action]");
    if (!button) return;
    const item = button.closest(".recent-item");
    const action = button.dataset.action;
    if (action === "sample") return loadSample();
    if (action === "delete") {
      // Confirm in place rather than with a dialog.
      button.closest(".recent-actions").innerHTML = `<span class="confirm-text">Delete this project?</span>
        <button type="button" class="btn danger small" data-action="confirm-delete">Delete</button>
        <button type="button" class="btn quiet small" data-action="cancel-delete">Keep</button>`;
      item.querySelector('[data-action="cancel-delete"]').focus();
    } else if (action === "cancel-delete") {
      loadProjects();
    } else if (action === "confirm-delete") {
      const id = item.dataset.id;
      try {
        const response = await api(`/v1/projects/${encodeURIComponent(id)}`, { method: "DELETE" });
        if (!response.ok && response.status !== 404) throw new Error(`HTTP ${response.status}`);
        toast("Project deleted");
        try { localStorage.removeItem(`oa-checklist-${id}`); } catch (_) { /* ignore */ }
      } catch (error) {
        toast(`Could not delete: ${error.message}`, "error");
      }
      loadProjects();
    }
  }

  function loadSample() {
    clearAttachment();
    docText.value = SAMPLE_DOC;
    $("doc-title").value = "Tidewater (sample)";
    updateCount();
    showFormError("");
    if (location.hash.startsWith("#/project")) location.hash = "#/analyze";
    $("analyze").scrollIntoView({ block: "start", behavior: OA.prefersReducedMotion() ? "auto" : "smooth" });
    docText.focus({ preventScroll: true });
  }

  // -------------------------------------------------------------------------
  // Briefing rendering: lists, glossary as a definition list, first week as a checklist
  // -------------------------------------------------------------------------
  function inline(text) {
    return escapeHtml(text)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  }

  function checklistState(id) {
    try { return JSON.parse(localStorage.getItem(`oa-checklist-${id}`) || "{}"); } catch (_) { return {}; }
  }

  // Sections the server lists one entry per topic or name (see briefing.py finalize_section_text).
  const GROUPED_KEYS = new Set(["risks", "tech_stack", "data"]);

  function renderRich(key, text) {
    const trimmed = text.trim();
    if (/^not covered in the document\.?$/i.test(trimmed)) {
      return `<p class="not-covered">Not covered in the document.</p>`;
    }
    const checks = key === "first_week" ? checklistState(state.project?.project_id) : null;
    const lines = trimmed.split(/\r?\n/);
    const out = [];
    let list = null; // {type, items}
    let para = [];
    const flushPara = () => {
      if (para.length) out.push(`<p>${inline(para.join(" "))}</p>`);
      para = [];
    };
    const flushList = () => {
      if (!list) return;
      if (list.type === "dl") {
        out.push(`<dl class="glossary">${list.items.map((i) => `<div><dt>${inline(i.term)}</dt><dd>${inline(i.def)}</dd></div>`).join("")}</dl>`);
      } else if (list.type === "grouped") {
        const sentence = (text) => inline(text.charAt(0).toUpperCase() + text.slice(1) + ".");
        out.push(`<ul class="grouped">${list.items.map((i) => i.details.length > 1
          ? `<li><strong>${inline(i.topic)}</strong><ul>${i.details.map((d) => `<li>${sentence(d)}</li>`).join("")}</ul></li>`
          : i.details.length === 1
            ? `<li><strong>${inline(i.topic)}</strong>: ${sentence(i.details[0])}</li>`
            : `<li><strong>${inline(i.topic)}</strong></li>`).join("")}</ul>`);
      } else if (list.type === "check") {
        out.push(`<ul class="checklist">${list.items.map((item) => {
          const done = Boolean(checks && checks[item]);
          return `<li class="${done ? "done" : ""}"><label><input type="checkbox" data-item="${escapeHtml(item)}"${done ? " checked" : ""}><span>${inline(item)}</span></label></li>`;
        }).join("")}</ul>`);
      } else {
        out.push(`<${list.type}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.type}>`);
      }
      list = null;
    };
    for (const raw of lines) {
      const line = raw.trim();
      if (!line) { flushPara(); flushList(); continue; }
      const bullet = line.match(/^[-*•]\s+(.*)$/);
      const numbered = line.match(/^\d+[.)]\s+(.*)$/);
      const heading = line.match(/^#{1,4}\s+(.*)$/);
      if (heading) { flushPara(); flushList(); out.push(`<h3>${inline(heading[1])}</h3>`); continue; }
      // Quoted lines from the source ("> ...") read as ordinary text; drop the marker.
      const quote = line.match(/^>\s?(.*)$/);
      if (quote) { flushList(); if (quote[1]) para.push(quote[1]); continue; }
      if (bullet || numbered) {
        flushPara();
        const item = (bullet || numbered)[1];
        let type = numbered ? "ol" : "ul";
        let entry = item;
        if (key === "first_week") type = "check";
        else if (key === "glossary") {
          const m = item.match(/^\*{0,2}([^:]{1,60}?)\*{0,2}:\s+(.+)$/);
          if (m) { type = "dl"; entry = { term: m[1], def: m[2] }; }
        } else if (GROUPED_KEYS.has(key)) {
          // The server lists one entry per topic or name, variants after it:
          // "- FastAPI: may not be running; Swagger may not load" or "- Docker: Desktop; Compose".
          const m = item.match(/^([^:]{1,70}):\s+(.+)$/);
          type = "grouped";
          entry = m && !/^https?$/i.test(m[1])
            ? { topic: m[1], details: m[2].replace(/\.\s*$/, "").split(/;\s+/).filter(Boolean) }
            : { topic: item.replace(/\.\s*$/, ""), details: [] };
        }
        if (!list || list.type !== type) { flushList(); list = { type, items: [] }; }
        list.items.push(entry);
        continue;
      }
      flushList();
      para.push(line);
    }
    flushPara();
    flushList();
    return out.join("");
  }

  const STATE_LABELS = { pending: "Waiting", streaming: "Writing…", done: "Done", error: "Failed", empty: "Not covered" };

  function sectionState(section) {
    if (section.state === "done" && /^not covered in the document\.?$/i.test((section.text || "").trim())) return "empty";
    return section.state;
  }

  function buildSections(list) {
    state.sections = list.map((s) => ({ key: s.key, title: s.title || SECTION_TITLES[s.key] || s.key, text: s.text || "", state: s.state || "pending", ms: s.ms ?? null }));
    $("toc").innerHTML = state.sections
      .map((s) => `<li><a href="#" data-key="${escapeHtml(s.key)}" id="toc-${escapeHtml(s.key)}"><span class="dot" aria-hidden="true"></span><span>${escapeHtml(s.title)}</span><span class="visually-hidden toc-state"></span></a></li>`)
      .join("");
    $("sections").innerHTML = state.sections
      .map((s) => `<section class="brief-card${s.key === "summary" ? " lead" : ""}" id="sec-${escapeHtml(s.key)}" aria-labelledby="h-${escapeHtml(s.key)}">
          <header class="brief-head">
            <h2 id="h-${escapeHtml(s.key)}">${escapeHtml(s.title)}</h2>
            <span class="sec-state"></span>
          </header>
          <div class="sec-body"></div>
        </section>`)
      .join("");
    state.sections.forEach(paintSection);
  }

  function paintSection(section) {
    const card = $(`sec-${section.key}`);
    if (!card) return;
    const st = sectionState(section);
    card.dataset.state = st;
    const label = st === "done" && section.ms != null ? formatSeconds(section.ms) : STATE_LABELS[st];
    card.querySelector(".sec-state").textContent = label;
    const body = card.querySelector(".sec-body");
    if (section.text) body.innerHTML = renderRich(section.key, section.text);
    else if (st === "pending") body.innerHTML = `<div class="skeleton" aria-hidden="true"><i></i><i></i><i></i></div>`;
    else if (st === "streaming") body.innerHTML = `<span class="typing" role="img" aria-label="Writing"><i></i><i></i><i></i></span>`;
    else if (st === "error") body.innerHTML = `<p class="sec-error">${escapeHtml(section.error || "This section could not be written.")}</p>`;
    else body.innerHTML = `<p class="not-covered">Nothing was written for this section.</p>`;
    if (st === "error" && section.text && section.error) body.insertAdjacentHTML("beforeend", `<p class="sec-error">${escapeHtml(section.error)}</p>`);
    const toc = $(`toc-${section.key}`);
    if (toc) {
      toc.dataset.state = st;
      toc.querySelector(".toc-state").textContent = `, ${STATE_LABELS[st]}`;
    }
  }

  function briefingProgress() {
    const done = state.sections.filter((s) => s.state === "done" || s.state === "error").length;
    const total = state.sections.length;
    const bar = $("brief-progress");
    if (!total) { bar.hidden = true; return; }
    bar.hidden = false;
    bar.querySelector(".bar span").style.width = `${(done / total) * 100}%`;
    const streaming = Boolean(state.briefingController);
    const m = state.briefingMetrics;
    let text;
    if (streaming) text = `Writing the briefing · ${done} of ${total} sections`;
    else if (m) text = `Briefing ready · first words in ${formatSeconds(m.first_token_ms)} · all sections in ${formatSeconds(m.total_ms)}${m.map_reduce ? " · long document, read in parts" : ""}`;
    else text = done === total ? "Briefing ready" : `${done} of ${total} sections`;
    bar.querySelector(".progress-text").textContent = text;
    bar.classList.toggle("running", streaming);
  }

  async function streamBriefing(refresh = false) {
    const project = state.project;
    if (!project || state.briefingController) return;
    const controller = new AbortController();
    state.briefingController = controller;
    state.briefingMetrics = null;
    $("brief-notices").innerHTML = "";
    setBriefingButtons();
    if (!state.sections.length || refresh) buildSections(SECTION_ORDER.map((key) => ({ key })));
    briefingProgress();
    const byKey = () => new Map(state.sections.map((s) => [s.key, s]));
    let sections = byKey();
    let pending = new Set();
    let frame = 0;
    const repaint = (section) => {
      pending.add(section);
      if (frame) return;
      frame = requestAnimationFrame(() => {
        frame = 0;
        pending.forEach(paintSection);
        pending = new Set();
      });
    };
    try {
      const response = await api(`/v1/projects/${encodeURIComponent(project.project_id)}/briefing`, {
        method: "POST",
        body: JSON.stringify(refresh ? { refresh: true } : {}),
        signal: controller.signal,
      });
      if (!response.ok) {
        const message = await errorText(response, "");
        briefingFailure(response.status, message);
        return;
      }
      await readNdjson(response, (event) => {
        if (project !== state.project) return;
        switch (event.type) {
          case "start":
            buildSections(event.sections.map((s) => ({ key: s.key, title: s.title })));
            sections = byKey();
            if (event.model) setModelChip(event.llm, event.model);
            // A fresh briefing speaks its summary while it is written; a saved one stays quiet.
            if (!event.cached && speakSummaryEnabled()) startLiveSummary();
            break;
          case "section": {
            const s = sections.get(event.key);
            if (s) { s.state = "streaming"; s.text = ""; if (event.title) s.title = event.title; repaint(s); }
            break;
          }
          case "token": {
            const s = sections.get(event.key);
            if (s) { s.state = "streaming"; s.text += event.text; repaint(s); }
            if (event.key === "summary" && s) feedLiveSummary(s.text, false);
            break;
          }
          case "section_done": {
            const s = sections.get(event.key);
            if (s) {
              // The server's final text has repeated lines and stray "not covered" items removed.
              if (typeof event.text === "string") s.text = event.text;
              s.state = "done"; s.ms = event.ms; repaint(s); briefingProgress();
            }
            if (event.key === "summary" && s) feedLiveSummary(s.text, true);
            break;
          }
          case "notice":
            addBriefNotice(event.message);
            break;
          case "error": {
            const s = event.key ? sections.get(event.key) : null;
            if (s) { s.state = "error"; s.error = event.message; repaint(s); briefingProgress(); }
            else addBriefNotice(event.message, "error");
            break;
          }
          case "metrics":
            state.briefingMetrics = event;
            break;
        }
      });
      state.project.briefing = Object.fromEntries(state.sections.map((s) => [s.key, s.text || null]));
      announce("The project briefing is ready.");
      // Start drawing the architecture now, while the trainee reads: by the time they open the
      // Architecture tab it is usually ready, and that tab waits on this same request.
      if (project === state.project && !project.diagram) requestDiagram(project).catch(() => {});
    } catch (error) {
      if (error.name === "AbortError") return;
      addBriefNotice(`The connection dropped while writing the briefing: ${error.message}. Use Regenerate to try again.`, "error");
    } finally {
      if (state.briefingController === controller) state.briefingController = null;
      for (const s of state.sections) if (s.state === "streaming" || s.state === "pending") { s.state = s.text ? "done" : "error"; s.error = s.error || "The briefing stopped before this section."; paintSection(s); }
      briefingProgress();
      setBriefingButtons();
    }
  }

  function briefingFailure(status, message) {
    for (const s of state.sections) { if (s.state !== "done") { s.state = "error"; s.error = "Not written."; paintSection(s); } }
    if (status === 503) {
      addBriefNotice(`${message || "No language model is available."} ${ollamaHint(message)}`.trim(), "error");
    } else if (status === 429) {
      addBriefNotice("The assistant is busy with another request. Try Regenerate in a moment.", "error");
    } else if (status === 404) {
      addBriefNotice("This project is no longer on the server.", "error");
    } else {
      addBriefNotice(message || `The briefing request failed (HTTP ${status}).`, "error");
    }
  }

  // The server's 503 message usually names the command already; only add ours when it doesn't.
  function ollamaHint(message = "") {
    if (/ollama pull/i.test(message)) return "";
    const pl = state.config?.project_llm || state.config || {};
    const model = pl.llm === "ollama" ? pl.model : "llama3.2";
    return `To run a model locally, install Ollama and run “ollama pull ${model}”, then try again.`;
  }

  function addBriefNotice(message, kind = "") {
    const node = document.createElement("div");
    node.className = `notice ${kind}`;
    node.textContent = message;
    $("brief-notices").appendChild(node);
  }

  function setBriefingButtons() {
    const busy = Boolean(state.briefingController);
    const hasText = state.sections.some((s) => s.text);
    $("regen-btn").disabled = busy;
    $("copy-md-btn").disabled = !hasText;
    $("download-md-btn").disabled = !hasText;
    $("print-btn").disabled = !hasText;
    const summary = state.sections.find((s) => s.key === "summary");
    $("listen-btn").disabled = !(summary && summary.text && summary.state === "done") && !state.listen;
  }

  function briefingMarkdown() {
    const p = state.project;
    const lines = [`# ${p.title}`, "", `${formatNumber(p.words)} words · ${p.reading_minutes} min read · briefing by ${p.model || p.llm}`, ""];
    for (const s of state.sections) {
      lines.push(`## ${s.title}`, "", (s.text || "_Not written._").trim(), "");
    }
    return lines.join("\n");
  }

  function slug(text) {
    return String(text).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 60) || "project";
  }

  // -------------------------------------------------------------------------
  // "Listen to summary": stream PCM from /v1/tts/stream and play it as it arrives
  // -------------------------------------------------------------------------
  const listenOwner = { name: "summary" };

  function plainSpeech(text) {
    return text
      .replace(/`([^`]+)`/g, "$1")
      .replace(/\*\*([^*]+)\*\*/g, "$1")
      .replace(/^\s*[-*•]\s+/gm, "")
      .replace(/\[\d+\]/g, "")
      .trim()
      .slice(0, 5000);
  }

  function setListenButton(on) {
    const button = $("listen-btn");
    button.classList.toggle("on", on);
    button.setAttribute("aria-pressed", String(on));
    button.querySelector(".label").textContent = on ? "Stop listening" : "Listen to summary";
  }

  function stopListening() {
    if (!state.listen) return;
    state.listen.controller.abort();
    state.listen = null;
    if (player.owner === listenOwner) player.stop();
    setListenButton(false);
    setBriefingButtons();
  }

  player.subscribe((owner) => {
    if (owner !== listenOwner || !state.listen) return;
    const stoppedByOther = player.owner !== listenOwner;
    const finished = player.owner === listenOwner && !player.active && state.listen.streamDone;
    if (stoppedByOther || finished) stopListening();
  });

  // -------------------------------------------------------------------------
  // Speaking the summary while it is written: each finished sentence goes to the voice as soon as
  // it exists, one request at a time so the audio stays in order; while one sentence plays, the
  // next is already being synthesized, so playback is continuous.
  // -------------------------------------------------------------------------
  const SPEAK_SUMMARY_KEY = "speak-summary";
  const SENTENCE_END = /[.!?](?=\s+["'(\[]?[A-Z0-9])/g;

  function speakSummaryEnabled() {
    return localStorage.getItem(SPEAK_SUMMARY_KEY) !== "off";
  }

  function startLiveSummary() {
    stopListening();
    if (!player.running) return; // no click on the page yet, so the browser would block sound
    const listen = { controller: new AbortController(), streamDone: false, live: true, queue: [], spoken: 0, finished: false, wake: null };
    state.listen = listen;
    setListenButton(true);
    runLiveQueue(listen);
  }

  function feedLiveSummary(text, final) {
    const listen = state.listen;
    if (!listen || !listen.live || listen.finished) return;
    let cut = listen.spoken;
    if (final) {
      cut = text.length;
      listen.finished = true;
    } else {
      SENTENCE_END.lastIndex = listen.spoken;
      for (let m; (m = SENTENCE_END.exec(text)); ) cut = m.index + 1;
    }
    const piece = plainSpeech(text.slice(listen.spoken, cut));
    listen.spoken = cut;
    if (piece && !/^not covered in the document\.?$/i.test(piece)) listen.queue.push(piece);
    listen.wake?.();
  }

  async function runLiveQueue(listen) {
    try {
      while (state.listen === listen) {
        if (!listen.queue.length) {
          if (listen.finished) break;
          await new Promise((resolve) => { listen.wake = resolve; });
          listen.wake = null;
          continue;
        }
        const ok = await speakInto(listen, listen.queue.shift());
        if (!ok) return;
      }
      listen.streamDone = true;
      if (state.listen === listen && !player.active) stopListening();
    } catch (error) {
      if (error.name !== "AbortError") toast(`Speech stopped: ${error.message}`, "error");
      stopListening();
    }
  }

  async function listenToSummary() {
    if (state.listen) return stopListening();
    const summary = state.sections.find((s) => s.key === "summary");
    const text = summary ? plainSpeech(summary.text) : "";
    if (!text) return;
    await player.unlock();
    player.stop();
    const listen = { controller: new AbortController(), streamDone: false };
    state.listen = listen;
    setListenButton(true);
    try {
      const ok = await speakInto(listen, text);
      if (!ok) return;
      listen.streamDone = true;
      if (state.listen === listen && !player.active) stopListening();
    } catch (error) {
      if (error.name !== "AbortError") toast(`Speech stopped: ${error.message}`, "error");
      stopListening();
    }
  }

  // Streams one text through /v1/tts/stream into the player. False when speech had to stop.
  async function speakInto(listen, text) {
    {
      const response = await api("/v1/tts/stream", {
        method: "POST",
        body: JSON.stringify({ text, format: "pcm" }),
        signal: listen.controller.signal,
      });
      if (!response.ok) {
        toast(await errorText(response, `Speech failed (HTTP ${response.status}).`), "error");
        stopListening();
        return false;
      }
      if (!player.running) {
        toast("Your browser is blocking sound on this page. Check the tab's sound settings.", "error");
        stopListening();
        return false;
      }
      const rate = Number(response.headers.get("X-Sample-Rate")) || state.config?.sample_rate || 24000;
      const bytes = new OA.PcmByteStream();
      const reader = response.body.getReader();
      let batch = [];
      let batched = 0;
      const flush = () => {
        if (!batched || state.listen !== listen) return;
        const samples = new Int16Array(batched);
        let offset = 0;
        for (const part of batch) { samples.set(part, offset); offset += part.length; }
        batch = [];
        batched = 0;
        player.play(samples, rate, listenOwner);
      };
      for (;;) {
        const { value, done } = await reader.read();
        if (done || state.listen !== listen) break;
        const samples = bytes.push(value);
        if (samples.length) { batch.push(samples); batched += samples.length; }
        // Schedule about a fifth of a second at a time: small enough to start fast, big enough
        // to avoid thousands of tiny buffers.
        if (batched >= rate / 5) flush();
      }
      flush();
      return state.listen === listen;
    }
  }

  // -------------------------------------------------------------------------
  // Architecture diagram
  // -------------------------------------------------------------------------
  function diagramState(html) {
    $("diagram-host").innerHTML = "";
    const status = $("diagram-status");
    status.innerHTML = html;
    status.hidden = !html;
    $("diagram-stage").hidden = Boolean(html);
    $("diagram-tools").hidden = Boolean(html);
  }

  // One diagram request per project at a time, shared by the background prefetch (started when the
  // briefing finishes) and the Architecture tab. Resolves to {status, body, message}.
  function requestDiagram(project, refresh = false) {
    if (!refresh && project.diagramRequest) return project.diagramRequest;
    const request = api(`/v1/projects/${encodeURIComponent(project.project_id)}/diagram`, {
      method: "POST",
      body: JSON.stringify(refresh ? { refresh: true } : {}),
    }).then(async (response) => {
      if (response.ok) {
        const body = await response.json();
        project.diagram = body;
        return { status: response.status, body, message: "" };
      }
      return { status: response.status, body: null, message: await errorText(response, "") };
    });
    project.diagramRequest = request;
    // A failed request is forgotten, so the tab's Retry starts a fresh one.
    const forget = () => { if (project.diagramRequest === request) project.diagramRequest = null; };
    request.then((result) => { if (!result.body) forget(); }, forget);
    return request;
  }

  async function loadDiagram(refresh = false) {
    const project = state.project;
    if (!project || state.diagramLoading) return;
    if (project.diagram && !refresh) return showDiagram(project.diagram);
    state.diagramLoading = true;
    const started = performance.now();
    diagramState(`<div class="diagram-loading"><div class="blueprint-pulse" aria-hidden="true"></div>
      <p><strong>Drawing the architecture…</strong><br>Reading the document for components and how they connect. <span id="diagram-elapsed"></span></p></div>`);
    const timer = setInterval(() => {
      const el = $("diagram-elapsed");
      if (el) el.textContent = `${((performance.now() - started) / 1000).toFixed(0)} s`;
    }, 1000);
    try {
      const result = await requestDiagram(project, refresh);
      if (project !== state.project) return;
      if (!result.body) {
        const { message } = result;
        const response = { status: result.status };
        if (response.status === 503) {
          const text = message || "Drawing a diagram needs a language model.";
          const hint = ollamaHint(text);
          // Show a command such as "ollama pull llama3.2" in monospace so it is easy to copy.
          const body = escapeHtml(text).replace(/(ollama pull [\w.:/-]+)/i, "<code>$1</code>");
          diagramState(`<div class="diagram-error"><h3>No language model available</h3><p>${body}</p>${hint ? `<p class="hint">${escapeHtml(hint)}</p>` : ""}<p>The briefing and the Ask tab still work: they quote the document directly.</p><button type="button" class="btn" data-action="retry-diagram">Try again</button></div>`);
        } else if (response.status === 502) {
          diagramState(`<div class="diagram-error"><h3>The model's answer wasn't a usable diagram</h3><p>${escapeHtml(message || "The model returned something that could not be turned into a diagram.")} Models vary from run to run, so another try often works.</p><button type="button" class="btn primary" data-action="retry-diagram">Retry</button></div>`);
        } else {
          diagramState(`<div class="diagram-error"><h3>Could not draw the diagram</h3><p>${escapeHtml(message || `HTTP ${response.status}`)}</p><button type="button" class="btn" data-action="retry-diagram">Try again</button></div>`);
        }
        return;
      }
      showDiagram(result.body);
    } catch (error) {
      diagramState(`<div class="diagram-error"><h3>Connection problem</h3><p>${escapeHtml(error.message)}</p><button type="button" class="btn" data-action="retry-diagram">Try again</button></div>`);
    } finally {
      clearInterval(timer);
      state.diagramLoading = false;
    }
  }

  function showDiagram(diagram) {
    if (!diagram.nodes || !diagram.nodes.length) {
      diagramState(`<div class="diagram-error"><h3>No components found</h3><p>The document doesn't describe components clearly enough to draw. Try Regenerate, or ask about the architecture in the Ask tab.</p><button type="button" class="btn" data-action="regen-diagram">Regenerate</button></div>`);
      return;
    }
    diagramState("");
    state.diagram?.destroy();
    state.diagram = window.OADiagram.mount($("diagram-host"), diagram, {
      onSelect: renderNodeDetail,
      // On wide screens the details card floats over the right of the canvas.
      inset: () => (window.innerWidth > 900 ? $("node-detail").offsetWidth + 12 : 0),
    });
    const model = state.diagram.model;
    const kinds = [...new Set(model.nodes.map((n) => n.kind))];
    $("diagram-legend").innerHTML = kinds
      .map((k) => `<li><svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">${window.OADiagram.GLYPHS[k]}</svg>${escapeHtml(window.OADiagram.KINDS[k].label)}</li>`)
      .join("");
    $("diagram-legend").querySelectorAll("li").forEach((li, i) => { li.dataset.family = window.OADiagram.KINDS[kinds[i]].family; });
    const by = diagram.llm === "extractive" || diagram.source === "heuristic" ? "found by keyword rules" : `drawn by ${escapeHtml(diagram.model || diagram.llm || "the model")}`;
    $("diagram-meta").innerHTML = `${model.nodes.length} components · ${model.edges.length} connections · ${by}${diagram.ms != null ? ` in ${formatSeconds(diagram.ms)}` : ""}${diagram.source ? ` · source: ${escapeHtml(diagram.source)}` : ""}
      <br><span class="diagram-hint">Click a component for details. Drag to pan; ${$("diagram-host").dataset.direction === "down" ? "Ctrl+scroll" : "scroll"} or use the buttons to zoom.</span>`;
    const warnings = diagram.warnings || [];
    $("diagram-warnings").hidden = !warnings.length;
    $("diagram-warnings").innerHTML = warnings.length
      ? `<strong>Check against the document:</strong><ul>${warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}</ul>`
      : "";
    renderNodeDetail(null);
  }

  function renderNodeDetail(node) {
    const panel = $("node-detail");
    if (!node) {
      panel.innerHTML = "";
      panel.hidden = true;
      return;
    }
    panel.hidden = false;
    const link = (id, label) => {
      const other = node.byId(id);
      return `<li><button type="button" class="link" data-node="${escapeHtml(id)}">${escapeHtml(other ? other.label : id)}</button>${label ? ` <span class="edge-note">${escapeHtml(label)}</span>` : ""}</li>`;
    };
    panel.innerHTML = `
      <div class="detail-kind" data-family="${window.OADiagram.KINDS[node.kind].family}">${escapeHtml(node.kindLabel)}</div>
      <h3>${escapeHtml(node.label)}</h3>
      <p>${escapeHtml(node.description || "No description in the diagram.")}</p>
      ${node.incoming.length ? `<h4>Receives from</h4><ul>${node.incoming.map((e) => link(e.from, e.label)).join("")}</ul>` : ""}
      ${node.outgoing.length ? `<h4>Sends to</h4><ul>${node.outgoing.map((e) => link(e.to, e.label)).join("")}</ul>` : ""}
      <button type="button" class="btn quiet small" data-node="">Clear selection</button>`;
  }

  // -------------------------------------------------------------------------
  // Project page
  // -------------------------------------------------------------------------
  function setModelChip(llm, model, local) {
    OA.setChip($("model-chip"), modelChip(llm, model, local));
  }

  function resetProjectView() {
    state.briefingController?.abort();
    state.briefingController = null;
    stopListening();
    state.diagram?.destroy();
    state.diagram = null;
    state.sections = [];
    state.briefingMetrics = null;
    $("sections").innerHTML = "";
    $("toc").innerHTML = "";
    $("brief-notices").innerHTML = "";
    $("brief-progress").hidden = true;
    diagramState("");
    $("diagram-tools").hidden = true;
    $("diagram-stage").hidden = true;
    projectChat.reset();
  }

  async function openProject(id, tab) {
    if (!state.project || state.project.project_id !== id) {
      resetProjectView();
      state.project = null;
      $("p-title").textContent = "Loading…";
      $("p-meta").textContent = "";
      $("model-chip").hidden = true;
      let response;
      try {
        response = await api(`/v1/projects/${encodeURIComponent(id)}`);
      } catch (error) {
        $("p-title").textContent = "Could not reach the service";
        $("p-meta").textContent = error.message;
        return;
      }
      if (!response.ok) {
        $("p-title").textContent = response.status === 404 ? "Project not found" : "Could not open the project";
        $("p-meta").innerHTML = response.status === 404 ? `It may have been deleted. <a href="#/">Back to projects</a>` : `HTTP ${response.status}`;
        return;
      }
      const project = await response.json();
      if (!project.project_id) project.project_id = id;
      state.project = project;
      $("p-title").textContent = project.title;
      $("crumb-title").textContent = project.title;
      document.title = `${project.title} · Onboarding Assistant`;
      $("p-meta").innerHTML = [
        `${formatNumber(project.words)} words`,
        `${project.reading_minutes} min read`,
        project.passages != null ? `${formatNumber(project.passages)} passages` : "",
        project.created_at ? `added ${timeAgo(project.created_at)}` : "",
      ].filter(Boolean).map((t) => `<span>${escapeHtml(t)}</span>`).join("");
      const pl = state.config?.project_llm || {};
      setModelChip(project.llm || pl.llm || state.config?.llm, project.model || pl.model || state.config?.model, project.local ?? pl.local);
      $("ask-title").textContent = `Ask about ${project.title}`;
      const briefing = project.briefing;
      if (briefing && Object.values(briefing).some((v) => v)) {
        const keys = [...SECTION_ORDER.filter((k) => k in briefing), ...Object.keys(briefing).filter((k) => !SECTION_ORDER.includes(k))];
        buildSections(keys.map((key) => ({ key, text: briefing[key] || "", state: briefing[key] ? "done" : "error" })));
        briefingProgress();
        setBriefingButtons();
      } else {
        streamBriefing(false);
      }
    }
    showTab(tab);
  }

  function showTab(tab) {
    for (const name of ["briefing", "diagram", "ask"]) {
      const active = name === tab;
      $(`tab-${name}`).setAttribute("aria-selected", String(active));
      $(`tab-${name}`).tabIndex = active ? 0 : -1;
      $(`panel-${name}`).hidden = !active;
    }
    document.body.dataset.tab = tab;
    if (tab === "diagram" && state.project) {
      if (!state.diagram && !state.diagramLoading) loadDiagram(false);
      else state.diagram?.fit();
    }
  }

  // -------------------------------------------------------------------------
  // Routing
  // -------------------------------------------------------------------------
  function route() {
    const hash = location.hash || "#/";
    const match = hash.match(/^#\/project\/([^/]+)(?:\/(briefing|diagram|ask))?$/);
    document.querySelectorAll("[data-nav]").forEach((a) => a.removeAttribute("aria-current"));
    if (match) {
      $("view-home").hidden = true;
      $("view-project").hidden = false;
      openProject(decodeURIComponent(match[1]), match[2] || "briefing");
      window.scrollTo(0, 0);
      return;
    }
    $("view-project").hidden = true;
    $("view-home").hidden = false;
    document.body.dataset.tab = "";
    document.title = `${state.config?.company_name || "Your Company"} · Onboarding Assistant`;
    if (state.project) { resetProjectView(); state.project = null; }
    const analyze = hash === "#/analyze";
    document.querySelector(`[data-nav="${analyze ? "analyze" : "home"}"]`)?.setAttribute("aria-current", "page");
    if (analyze) {
      $("analyze").scrollIntoView({ block: "start" });
      docText.focus({ preventScroll: true });
    }
    loadProjects();
  }

  // -------------------------------------------------------------------------
  // Wiring
  // -------------------------------------------------------------------------
  const projectChat = new OA.ChatSession(
    {
      messages: $("pa-messages"), empty: $("pa-empty"), form: $("pa-composer"), question: $("pa-question"),
      send: $("pa-send"), mic: $("pa-mic"), voice: $("pa-voice"), speed: $("pa-speed"), speedValue: $("pa-speed-value"),
      speak: $("pa-speak"), clear: $("pa-clear"),
    },
    { endpoint: () => `/v1/projects/${encodeURIComponent(state.project?.project_id || "")}/ask` }
  );

  docText.dataset.placeholder = docText.placeholder;
  docText.addEventListener("input", updateCount);
  $("analyze-form").addEventListener("submit", submitDoc);
  $("sample-btn").addEventListener("click", loadSample);
  $("hero-sample").addEventListener("click", loadSample);
  $("file-input").addEventListener("change", (event) => { if (event.target.files[0]) attachFile(event.target.files[0]); });
  $("remove-file").addEventListener("click", clearAttachment);
  const drop = $("dropzone");
  ["dragenter", "dragover"].forEach((type) => drop.addEventListener(type, (event) => {
    if (![...(event.dataTransfer?.types || [])].includes("Files")) return;
    event.preventDefault();
    drop.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach((type) => drop.addEventListener(type, (event) => {
    if (type === "dragleave" && drop.contains(event.relatedTarget)) return;
    drop.classList.remove("dragging");
  }));
  drop.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (!file) return;
    event.preventDefault();
    attachFile(file);
  });
  $("recent-list").addEventListener("click", onRecentClick);
  $("refresh-projects").addEventListener("click", loadProjects);

  // Tabs: links keep the URL shareable; arrow keys move between tabs.
  const tabs = ["briefing", "diagram", "ask"];
  document.querySelector(".tabs").addEventListener("click", (event) => {
    const tab = event.target.closest("[role=tab]");
    if (!tab || !state.project) return;
    event.preventDefault();
    const name = tab.id.replace("tab-", "");
    history.replaceState(null, "", `#/project/${encodeURIComponent(state.project.project_id)}${name === "briefing" ? "" : `/${name}`}`);
    showTab(name);
  });
  document.querySelector(".tabs").addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    const current = tabs.findIndex((t) => $(`tab-${t}`).getAttribute("aria-selected") === "true");
    const next = tabs[(current + (event.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
    $(`tab-${next}`).focus();
    $(`tab-${next}`).click();
  });

  $("toc").addEventListener("click", (event) => {
    const link = event.target.closest("a[data-key]");
    if (!link) return;
    event.preventDefault();
    const card = $(`sec-${link.dataset.key}`);
    card?.scrollIntoView({ block: "start", behavior: OA.prefersReducedMotion() ? "auto" : "smooth" });
    card?.querySelector("h2")?.focus({ preventScroll: true });
  });
  // Highlight the section being read in the table of contents.
  if ("IntersectionObserver" in window) {
    const seen = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        const key = entry.target.id.replace("sec-", "");
        document.querySelectorAll("#toc a").forEach((a) => a.classList.toggle("current", a.dataset.key === key));
      }
    }, { rootMargin: "-90px 0px -65% 0px" });
    new MutationObserver(() => document.querySelectorAll(".brief-card").forEach((c) => seen.observe(c))).observe($("sections"), { childList: true });
  }

  $("sections").addEventListener("change", (event) => {
    const box = event.target.closest('input[type="checkbox"][data-item]');
    if (!box || !state.project) return;
    const key = `oa-checklist-${state.project.project_id}`;
    const checks = checklistState(state.project.project_id);
    if (box.checked) checks[box.dataset.item] = true;
    else delete checks[box.dataset.item];
    try { localStorage.setItem(key, JSON.stringify(checks)); } catch (_) { /* not remembered */ }
    box.closest("li").classList.toggle("done", box.checked);
  });

  $("regen-btn").addEventListener("click", () => {
    if (speakSummaryEnabled()) player.unlock();
    streamBriefing(true);
  });
  const speakToggle = $("speak-summary");
  speakToggle.checked = speakSummaryEnabled();
  speakToggle.addEventListener("change", () => {
    localStorage.setItem(SPEAK_SUMMARY_KEY, speakToggle.checked ? "on" : "off");
    if (!speakToggle.checked && state.listen?.live) stopListening();
  });
  $("copy-md-btn").addEventListener("click", async () => {
    toast((await OA.copyText(briefingMarkdown())) ? "Briefing copied as Markdown" : "Copy failed; use Download instead", "");
  });
  $("download-md-btn").addEventListener("click", () => OA.download(`${slug(state.project.title)}-briefing.md`, briefingMarkdown(), "text/markdown"));
  $("print-btn").addEventListener("click", () => window.print());
  $("listen-btn").addEventListener("click", listenToSummary);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && state.listen) stopListening();
  });

  $("zoom-in").addEventListener("click", () => state.diagram?.zoomIn());
  $("zoom-out").addEventListener("click", () => state.diagram?.zoomOut());
  $("zoom-fit").addEventListener("click", () => state.diagram?.fit());
  $("export-svg").addEventListener("click", () => {
    if (state.diagram) OA.download(`${slug(state.project.title)}-architecture.svg`, state.diagram.standaloneSvg(), "image/svg+xml");
  });
  $("export-png").addEventListener("click", async () => {
    if (!state.diagram) return;
    try {
      OA.download(`${slug(state.project.title)}-architecture.png`, await state.diagram.exportPng(2), "image/png");
    } catch (error) {
      toast(error.message, "error");
    }
  });
  $("copy-mermaid").addEventListener("click", async () => {
    const mermaid = state.project?.diagram?.mermaid;
    if (!mermaid) return toast("This diagram has no Mermaid source.", "error");
    toast((await OA.copyText(mermaid)) ? "Mermaid copied" : "Copy failed", "");
  });
  $("regen-diagram").addEventListener("click", () => loadDiagram(true));
  $("panel-diagram").addEventListener("click", (event) => {
    const action = event.target.closest("[data-action]")?.dataset.action;
    if (action === "retry-diagram") loadDiagram(false);
    if (action === "regen-diagram") loadDiagram(true);
    const nodeLink = event.target.closest("[data-node]");
    if (nodeLink && state.diagram) state.diagram.select(nodeLink.dataset.node || null);
  });
  $("pa-suggestions").addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (button) projectChat.ask(button.textContent);
  });

  // The question bar under the briefing and the diagram: ask, then show the answer streaming and
  // speaking in the Ask tab, where the box stays open for follow-ups.
  $("quick-ask").addEventListener("submit", (event) => {
    event.preventDefault();
    const input = $("quick-ask-input");
    const question = input.value.trim();
    if (!question || !state.project) return;
    input.value = "";
    history.replaceState(null, "", `#/project/${encodeURIComponent(state.project.project_id)}/ask`);
    showTab("ask");
    projectChat.ask(question);
  });

  // Old links to the chat (/?q=...) moved to /chat.
  const preset = new URLSearchParams(location.search).get("q");
  if (preset) {
    location.replace(`/chat?q=${encodeURIComponent(preset)}`);
    return;
  }

  window.addEventListener("hashchange", route);
  loadConfig().finally(route);
  updateCount();
})();
