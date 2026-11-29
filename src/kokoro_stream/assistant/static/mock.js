"use strict";

// Development mock, loaded only with ?mock=1. It fakes the /v1/projects endpoints with canned data
// and timed token streaming so the portal can be built and screenshotted without the backend.
// Other requests (config, tts, assistant ask) go to the real server; project "ask" is forwarded to
// /v1/assistant/ask. Extra flags: mockdiagram=502|503 forces a diagram error; mockspeed=<ms per token>;
// mockreal=1 sends project requests to the real server (keeping the helpers below);
// mocksubmit=1 loads the sample document and presses Analyze.
(function () {
  const realFetch = window.fetch.bind(window);
  const params = new URLSearchParams(location.search);
  const TOKEN_MS = Number(params.get("mockspeed") || 22);
  const DIAGRAM_FAILURE = params.get("mockdiagram");
  const REAL = params.get("mockreal") === "1";
  const NOW = Date.now() / 1000;

  const TIDEWATER_BRIEFING = {
    summary: "Tidewater is the internal platform that tracks parcels for the operations team at Example Freight Co. Dispatchers plan routes and answer customers in the Ops web app, drivers scan parcels and capture proof of delivery in a mobile app, and carrier status events flow in through Kafka. It handles about **180,000 tracking events a day** and predicts an ETA for every open shipment.",
    purpose: "- Show the live status of every shipment within 30 seconds of a carrier or driver event.\n- Predict and refresh an ETA for each open shipment.\n- Notify customers by SMS or email when a parcel is out for delivery, late or delivered.\n- Keep an auditable history of every status change for at least seven years.",
    architecture: "All client traffic goes through the **API gateway** (OAuth 2, rate limiting) to the **Shipments API**, a Go service that owns shipments, stops and manifests.\n\nCarrier webhooks land on a relay that writes to the `carrier-events` Kafka topic. The **Event ingester** workers consume it, normalize events and upsert them into Postgres, then hand customer-visible changes to the **Notification service**, which sends SMS and email through an external provider.\n\nThe Shipments API caches hot lookups in Redis (5 minute TTL), issues signed URLs so drivers upload POD photos straight to object storage, and calls the Python **ETA model** whenever a stop changes.",
    tech_stack: "- Go 1.22: Shipments API, Event ingester, Notification service\n- Python 3.11 with LightGBM and FastAPI: ETA model\n- TypeScript and React (web), React Native (driver app)\n- Postgres 15, Redis 7, Kafka 3.6, S3-compatible object storage\n- Kubernetes with Argo CD; Terraform for infrastructure",
    data: "Postgres holds shipments, stops, manifests and an append-only `events` table partitioned by month; partitions older than 13 months move to cold storage each quarter.\n\n- Personal data (names, phones, addresses) lives only in the `customers` table, encrypted at rest.\n- POD photos are kept for 18 months.",
    setup: "1. Install Docker Desktop, Go 1.22, Node 20 and Python 3.11.\n2. Clone the monorepo and run `make bootstrap` (starts Postgres, Redis and Kafka, loads seed data).\n3. Run `make dev`: Shipments API on port 8080, Ops web app on port 5173.\n4. Sign in with the seeded dispatcher account.\n5. For ETA work, run `make eta` (downloads a 40 MB model snapshot).",
    workflow: "Every change goes through a pull request with one approving review and a green CI run (unit tests, lint, gateway contract test). Merges deploy to staging automatically; production deploys happen on **Tuesday and Thursday mornings** after the on-call engineer checks staging. On-call rotates weekly.",
    glossary: "- POD: proof of delivery, a photo and signature captured at the door.\n- Manifest: the ordered list of stops a driver makes in one run.\n- Carrier event: a status update from a partner carrier, such as \"arrived at hub\".\n- ETA: estimated time of arrival, predicted per stop by the ETA model.\n- Depot: a site where parcels are sorted and loaded onto vans.",
    risks: "- The webhook relay is a single instance; some carriers send events only once, so a restart can lose updates.\n- The ETA model has not been retrained since spring and drifts in peak season.\n- SMS costs grow with volume and there is no per-customer rate limit.",
    first_week: "- Get access to the monorepo, the Tidewater board and the staging cluster.\n- Run the platform locally and follow one shipment from scan to delivered notification.\n- Read the last three incident reviews.\n- Pair with the on-call engineer for one deploy.\n- Pick a starter ticket labeled good-first-issue.",
  };

  const LEDGER_BRIEFING = {
    summary: "Ledgerline is a fictional billing service that turns usage records into monthly invoices for internal teams.",
    purpose: "- Produce accurate invoices on the first business day of each month.\n- Give teams a daily view of their spend.",
    architecture: "A nightly batch job reads usage from the warehouse, prices it with the rate card service and writes invoices to Postgres.",
    tech_stack: "- Python 3.11\n- Postgres 15\n- Airflow",
    data: "Not covered in the document.",
    setup: "Run `make up` and open the Airflow UI on port 8081.",
    workflow: "Not covered in the document.",
    glossary: "- Rate card: the price list per unit of usage.\n- True-up: a correction line on the next invoice.",
    risks: "- The rate card has no versioning.",
    first_week: "- Read the invoice runbook.\n- Shadow one month-end close.",
  };

  const TIDEWATER_DIAGRAM = {
    nodes: [
      { id: "dispatcher", label: "Dispatcher", kind: "user", description: "Operations staff who plan routes and answer customer questions." },
      { id: "driver_app", label: "Driver mobile app", kind: "client", description: "React Native app drivers use to scan parcels and capture proof of delivery." },
      { id: "ops_web", label: "Ops web app", kind: "frontend", description: "React app for dispatchers: routes, shipments, customer lookups." },
      { id: "carriers", label: "Partner carriers", kind: "external", description: "Third-party carriers that send status webhooks." },
      { id: "gateway", label: "API gateway", kind: "gateway", description: "Authenticates requests (OAuth 2) and applies rate limits; routes /v1/* to the Shipments API." },
      { id: "relay", label: "Webhook relay", kind: "service", description: "Single-instance relay that writes carrier webhooks to Kafka. Known risk: no redundancy." },
      { id: "kafka", label: "carrier-events topic", kind: "queue", description: "Kafka topic holding raw carrier status events." },
      { id: "shipments", label: "Shipments API", kind: "service", description: "Go service that owns shipments, stops and manifests." },
      { id: "ingester", label: "Event ingester", kind: "worker", description: "Pool of Go workers that normalize carrier events and upsert them into Postgres." },
      { id: "notify", label: "Notification service", kind: "service", description: "Sends SMS and email, and pushes updates to drivers." },
      { id: "eta", label: "ETA model", kind: "ml_model", description: "Python service serving a gradient-boosted ETA model trained on 18 months of history." },
      { id: "postgres", label: "Postgres", kind: "database", description: "Shipments, stops, manifests and the append-only events table, partitioned by month." },
      { id: "redis", label: "Redis cache", kind: "cache", description: "Hot lookups with a five-minute TTL." },
      { id: "bucket", label: "POD photo bucket", kind: "storage", description: "Object storage for proof-of-delivery photos, kept 18 months." },
      { id: "sms", label: "Messaging provider", kind: "external", description: "External SMS and email delivery provider." },
    ],
    edges: [
      { from: "dispatcher", to: "ops_web", label: "uses" },
      { from: "ops_web", to: "gateway", label: "HTTPS / JSON" },
      { from: "driver_app", to: "gateway", label: "HTTPS / JSON" },
      { from: "gateway", to: "shipments", label: "routes /v1/*" },
      { from: "carriers", to: "relay", label: "status webhooks" },
      { from: "relay", to: "kafka", label: "produces" },
      { from: "kafka", to: "ingester", label: "consumes" },
      { from: "ingester", to: "postgres", label: "upserts events" },
      { from: "ingester", to: "notify", label: "status changed" },
      { from: "shipments", to: "postgres", label: "reads / writes" },
      { from: "shipments", to: "redis", label: "caches lookups" },
      { from: "shipments", to: "eta", label: "requests ETA" },
      { from: "eta", to: "postgres", label: "reads history" },
      { from: "shipments", to: "bucket", label: "signs upload URLs" },
      { from: "driver_app", to: "bucket", label: "uploads POD photos" },
      { from: "notify", to: "sms", label: "sends SMS / email" },
      { from: "notify", to: "driver_app", label: "push updates" },
    ],
    groups: [
      { id: "core", label: "Core platform", members: ["shipments", "ingester", "notify", "eta"] },
      { id: "stores", label: "Data stores", members: ["postgres", "redis", "bucket"] },
    ],
    source: "llm",
    ms: 4180,
    llm: "ollama",
    model: "llama3.2",
    warnings: ["The document does not say where the Webhook relay runs; it is drawn as a service."],
  };
  TIDEWATER_DIAGRAM.mermaid = "flowchart LR\n" +
    TIDEWATER_DIAGRAM.nodes.map((n) => `  ${n.id}["${n.label}"]`).join("\n") + "\n" +
    TIDEWATER_DIAGRAM.edges.map((e) => `  ${e.from} -->|${e.label}| ${e.to}`).join("\n");

  const TITLES = {
    summary: "In one minute", purpose: "Goals and scope", architecture: "Architecture and components", tech_stack: "Tech stack",
    data: "Data and integrations", setup: "Getting started", workflow: "Team and process", glossary: "Glossary",
    risks: "Risks and open questions", first_week: "Your first week",
  };

  const projects = new Map();
  let seeded = false;

  function stats(text) {
    const words = (text.match(/\S+/g) || []).length;
    return {
      chars: text.length,
      words,
      passages: Math.max(1, Math.ceil(text.length / 700)),
      headings: (text.match(/^#{1,3}\s+.+$/gm) || []).map((h) => h.replace(/^#+\s+/, "")),
      reading_minutes: Math.max(1, Math.round(words / 230)),
    };
  }

  function seed() {
    if (seeded) return;
    seeded = true;
    const sample = window.OA_SAMPLE_DOC || "# Tidewater\n\nSample.";
    projects.set("tidewater", {
      project_id: "tidewater", title: "Tidewater (sample)", ...stats(sample), llm: "ollama", model: "llama3.2", local: true,
      created_at: NOW - 600, briefing: null, diagram: null, canned: TIDEWATER_BRIEFING,
    });
    projects.set("ledgerline", {
      project_id: "ledgerline", title: "Ledgerline billing service", chars: 9200, words: 1480, passages: 14, headings: [],
      reading_minutes: 6, llm: "ollama", model: "llama3.2", local: true, created_at: NOW - 3 * 86400,
      briefing: LEDGER_BRIEFING, diagram: null, canned: LEDGER_BRIEFING,
    });
  }

  function summary(p) {
    const { briefing, diagram, canned, ...rest } = p;
    return { ...rest, has_briefing: Boolean(briefing), has_diagram: Boolean(diagram) };
  }

  const json = (body, status = 200) => new Response(status === 204 ? null : JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  function briefingStream(project, signal) {
    const encoder = new TextEncoder();
    const canned = project.canned || TIDEWATER_BRIEFING;
    return new ReadableStream({
      async start(controller) {
        const send = (event) => controller.enqueue(encoder.encode(`${JSON.stringify(event)}\n`));
        const started = performance.now();
        let firstToken = null;
        const sections = {};
        send({ type: "start", sections: Object.keys(TITLES).map((key) => ({ key, title: TITLES[key] })), llm: project.llm, model: project.model });
        await sleep(400);
        for (const key of Object.keys(TITLES)) {
          if (signal?.aborted) return controller.close();
          const sectionStart = performance.now();
          send({ type: "section", key, title: TITLES[key] });
          const pieces = (canned[key] || "Not covered in the document.").match(/\S+\s*|\s+/g) || [];
          for (let i = 0; i < pieces.length; i += 2) {
            if (signal?.aborted) return controller.close();
            if (firstToken === null) firstToken = performance.now() - started;
            send({ type: "token", key, text: pieces.slice(i, i + 2).join("") });
            await sleep(TOKEN_MS);
          }
          sections[key] = Math.round(performance.now() - sectionStart);
          send({ type: "section_done", key, ms: sections[key] });
        }
        project.briefing = { ...canned };
        send({ type: "metrics", first_token_ms: Math.round(firstToken), total_ms: Math.round(performance.now() - started), sections, llm: project.llm, model: project.model, map_reduce: false });
        send({ type: "done" });
        controller.close();
      },
    });
  }

  async function handle(url, init) {
    seed();
    const method = (init.method || "GET").toUpperCase();
    const path = url.pathname;
    if (path === "/v1/projects" && method === "GET") {
      return json({ projects: [...projects.values()].sort((a, b) => b.created_at - a.created_at).map(summary) });
    }
    if (path === "/v1/projects" && method === "POST") {
      let text = "", title = "";
      if (init.body instanceof FormData) {
        const file = init.body.get("file");
        title = init.body.get("title") || "";
        if (file && /\.(pdf|docx)$/i.test(file.name)) {
          return json({ error: `Reading ${file.name.split(".").pop().toUpperCase()} files needs an extra library on the server (pip install pypdf python-docx). Paste the text instead.` }, 415);
        }
        text = file ? await file.text() : "";
      } else {
        const body = JSON.parse(init.body || "{}");
        text = body.text || "";
        title = body.title || "";
      }
      if (!text.trim()) return json({ error: "The document is empty." }, 400);
      if (text.length > 200000) return json({ error: "The document is longer than 200,000 characters." }, 413);
      const id = Math.random().toString(16).slice(2, 14);
      const heading = (text.match(/^#\s+(.+)$/m) || [])[1];
      const isSample = text === window.OA_SAMPLE_DOC;
      const project = {
        project_id: id, title: title || heading || "Untitled project", ...stats(text), llm: "ollama", model: "llama3.2", local: true,
        created_at: Date.now() / 1000, briefing: null, diagram: null, canned: isSample ? TIDEWATER_BRIEFING : LEDGER_BRIEFING,
      };
      projects.set(id, project);
      await sleep(300);
      return json(summary(project), 201);
    }
    const match = path.match(/^\/v1\/projects\/([^/]+)(?:\/(briefing|diagram|ask))?$/);
    if (!match) return null;
    const project = projects.get(decodeURIComponent(match[1]));
    if (!project) return json({ error: "unknown project" }, 404);
    const action = match[2];
    if (!action && method === "GET") return json({ ...summary(project), briefing: project.briefing, diagram: project.diagram });
    if (!action && method === "DELETE") { projects.delete(project.project_id); return new Response(null, { status: 204 }); }
    if (action === "briefing") {
      return new Response(briefingStream(project, init.signal), { headers: { "Content-Type": "application/x-ndjson" } });
    }
    if (action === "diagram") {
      await sleep(900);
      if (DIAGRAM_FAILURE === "503") return json({ error: "No language model is available (Ollama is not running at http://127.0.0.1:11434)." }, 503);
      if (DIAGRAM_FAILURE === "502") return json({ error: "The model returned JSON with no edges." }, 502);
      project.diagram = TIDEWATER_DIAGRAM;
      return json(TIDEWATER_DIAGRAM);
    }
    if (action === "ask") return realFetch("/v1/assistant/ask", init);
    return null;
  }

  window.fetch = async (input, init = {}) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    if (url.origin === location.origin) {
      if (url.pathname.startsWith("/v1/projects") && !REAL) {
        const response = await handle(url, init);
        if (response) return response;
      }
      if (url.pathname === "/v1/assistant/config") {
        const response = await realFetch(input, init);
        if (!response.ok) return response;
        const config = await response.json();
        return json({ company_name: "Example Company", max_doc_chars: 200000, ...config });
      }
    }
    return realFetch(input, init);
  };
  // mockselect=<node id> clicks that diagram node once it is drawn (for screenshots).
  const selectId = params.get("mockselect");
  if (selectId) {
    const timer = setInterval(() => {
      const node = document.querySelector(`.diagram-svg .node[data-id="${CSS.escape(selectId)}"]`);
      if (!node) return;
      clearInterval(timer);
      const opts = { bubbles: true, button: 0, pointerId: 1, clientX: 0, clientY: 0 };
      node.dispatchEvent(new PointerEvent("pointerdown", opts));
      node.dispatchEvent(new PointerEvent("pointerup", opts));
    }, 200);
  }
  if (params.get("mocksubmit") === "1") {
    const timer = setInterval(() => {
      const sample = document.getElementById("sample-btn");
      if (!sample || !document.getElementById("privacy").className.includes("privacy ")) return;
      clearInterval(timer);
      sample.click();
      document.getElementById("analyze-form").requestSubmit();
    }, 200);
  }
  // mockask=<question> asks it in the project's Ask tab once the page is ready (for screenshots).
  const question = params.get("mockask");
  if (question) {
    const timer = setInterval(() => {
      const box = document.getElementById("pa-question");
      if (!box || !box.offsetParent || !document.getElementById("pa-voice").options.length) return;
      clearInterval(timer);
      box.value = question;
      document.getElementById("pa-composer").requestSubmit();
    }, 200);
  }
  console.info("[mock] /v1/projects is mocked");
})();
