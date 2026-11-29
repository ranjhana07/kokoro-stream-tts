"use strict";

// Shared code for the portal (index.html) and the docs chat (chat.html): API access with the
// API-key prompt, gapless PCM playback, an NDJSON reader and the streaming chat with voice.
// Everything is exposed on window.OA; there is no build step.
(function () {
  // -------------------------------------------------------------------------
  // API access. If the service has API_KEYS set, the first 401 asks for a key
  // and keeps it in localStorage for later requests.
  // -------------------------------------------------------------------------
  const KEY_STORAGE = "assistant-api-key";

  function storageGet(key) {
    try { return localStorage.getItem(key); } catch (_) { return null; }
  }

  function storageSet(key, value) {
    try { localStorage.setItem(key, value); } catch (_) { /* private mode: not remembered */ }
  }

  function authHeaders() {
    const key = storageGet(KEY_STORAGE);
    return key ? { "X-API-Key": key } : {};
  }

  async function api(path, options = {}, retried = false) {
    const json = typeof options.body === "string";
    const response = await fetch(path, {
      ...options,
      headers: { ...(json ? { "Content-Type": "application/json" } : {}), ...authHeaders(), ...(options.headers || {}) },
    });
    if (response.status === 401 && !retried) {
      const key = window.prompt("This assistant needs an API key:");
      if (key && key.trim()) {
        storageSet(KEY_STORAGE, key.trim());
        return api(path, options, true);
      }
    }
    return response;
  }

  async function errorText(response, fallback) {
    const body = await response.json().catch(() => ({}));
    return body.error || body.message || fallback || `Request failed (HTTP ${response.status}).`;
  }

  // Reads a newline-delimited JSON response and calls onEvent for each object as it arrives.
  async function readNdjson(response, onEvent) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffered = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffered += decoder.decode(value, { stream: true });
      let newline;
      while ((newline = buffered.indexOf("\n")) >= 0) {
        const line = buffered.slice(0, newline);
        buffered = buffered.slice(newline + 1);
        if (line.trim()) onEvent(JSON.parse(line));
      }
    }
    if (buffered.trim()) onEvent(JSON.parse(buffered));
  }

  // -------------------------------------------------------------------------
  // Gapless playback of int16 PCM chunks with the Web Audio API. Each chunk is
  // scheduled right after the previous one, so audio plays while more arrives.
  // The player remembers which message the scheduled audio belongs to ("owner"),
  // so pages can show what is speaking.
  // -------------------------------------------------------------------------
  class PcmPlayer {
    constructor() {
      this.context = null;
      this.nextStart = 0;
      this.nodes = new Set();
      this.owner = null;
      this.listeners = new Set();
    }

    // Must run inside a user gesture (click or key press), or browsers keep audio muted.
    unlock() {
      if (!this.context) {
        const Context = window.AudioContext || window.webkitAudioContext;
        if (!Context) return Promise.resolve();
        this.context = new Context();
      }
      if (this.context.state === "suspended") return this.context.resume().catch(() => {});
      return Promise.resolve();
    }

    get running() {
      return Boolean(this.context) && this.context.state === "running";
    }

    // True while scheduled audio has not finished playing.
    get active() {
      return this.nodes.size > 0;
    }

    static decode(base64) {
      const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
      return new Int16Array(bytes.buffer, 0, bytes.byteLength >> 1);
    }

    // Schedules one chunk of int16 samples; returns the performance.now() time at which it will be heard.
    play(samples, sampleRate, owner = null) {
      const floats = new Float32Array(samples.length);
      for (let i = 0; i < samples.length; i++) floats[i] = samples[i] / 32768;
      const buffer = this.context.createBuffer(1, Math.max(1, floats.length), sampleRate);
      buffer.copyToChannel(floats, 0);
      const node = this.context.createBufferSource();
      node.buffer = buffer;
      node.connect(this.context.destination);
      const now = this.context.currentTime;
      const startAt = Math.max(now + 0.02, this.nextStart);
      node.start(startAt);
      this.nextStart = startAt + buffer.duration;
      this.nodes.add(node);
      node.onended = () => {
        this.nodes.delete(node);
        if (!this.nodes.size) this.notify(this.owner);
      };
      const previous = this.owner;
      this.owner = owner;
      this.notify(previous, owner);
      return performance.now() + (startAt - now) * 1000;
    }

    stop() {
      for (const node of this.nodes) {
        node.onended = null;
        try { node.stop(); } catch (_) { /* already stopped */ }
      }
      this.nodes.clear();
      this.nextStart = 0;
      const previous = this.owner;
      this.owner = null;
      this.notify(previous);
    }

    subscribe(listener) {
      this.listeners.add(listener);
    }

    notify(...owners) {
      for (const owner of new Set(owners)) {
        if (!owner) continue;
        for (const listener of this.listeners) listener(owner);
      }
    }
  }

  // Turns a raw int16 LE byte stream into whole sample chunks, carrying an odd byte across reads.
  class PcmByteStream {
    constructor() {
      this.carry = null;
    }

    push(bytes) {
      let data = bytes;
      if (this.carry !== null) {
        data = new Uint8Array(bytes.length + 1);
        data[0] = this.carry;
        data.set(bytes, 1);
        this.carry = null;
      }
      if (data.length % 2) {
        this.carry = data[data.length - 1];
        data = data.subarray(0, data.length - 1);
      }
      // Copy so the Int16Array starts on an aligned offset.
      return new Int16Array(data.slice().buffer);
    }
  }

  const player = new PcmPlayer();

  // -------------------------------------------------------------------------
  // Small helpers
  // -------------------------------------------------------------------------
  function escapeHtml(text) {
    return String(text ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function formatMs(value) {
    if (value === null || value === undefined) return "–";
    if (value < 1) return "<1 ms";
    return value >= 10000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`;
  }

  function formatSeconds(ms) {
    if (ms === null || ms === undefined) return "–";
    if (ms < 1000) return ms < 1 ? "<1 ms" : `${Math.round(ms)} ms`;
    return `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)} s`;
  }

  function prefersReducedMotion() {
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

  function announce(text) {
    const region = document.getElementById("announcer");
    if (!region) return;
    // Clearing first makes screen readers announce the text even if it repeats.
    region.textContent = "";
    setTimeout(() => { region.textContent = text; }, 50);
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (_) {
      const area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      let ok = false;
      try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
      area.remove();
      return ok;
    }
  }

  function download(filename, content, type) {
    const blob = content instanceof Blob ? content : new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const DEVICE_LABELS = { cuda: "GPU (CUDA)", directml: "GPU (DirectML)", cpu: "CPU" };

  function engineName(engine) {
    const name = String(engine || "speech").replace(/Engine$/, "");
    return name === "Sine" ? "Sine test tone" : name;
  }

  // Describes the voice engine for a status chip: GPU is green, CPU is amber.
  function describeEngine(config) {
    const device = String(config.engine_device || "cpu").toLowerCase();
    const deviceLabel = DEVICE_LABELS[device] || device.toUpperCase();
    const name = engineName(config.engine);
    const gpu = device === "cuda" || device === "directml";
    const title = gpu
      ? `Speech is synthesized by ${name} on the ${deviceLabel}, so first audio comes quickly. ${config.sample_rate} Hz.`
      : `Speech is synthesized by ${name} on the CPU. It works, but first audio is slower than on a GPU. ${config.sample_rate} Hz.`;
    return { text: `${name} · ${deviceLabel}`, kind: gpu ? "gpu" : "cpu", title, deviceLabel };
  }

  function describeModel(config) {
    if (config.llm === "ollama") {
      return { text: `${config.model} · local, free`, kind: "ok", title: "Answers are written by a local model through Ollama; nothing leaves this machine" };
    }
    if (config.llm === "claude") {
      return { text: `${config.model}${config.effort ? ` · ${config.effort} effort` : ""}`, kind: "ok", title: "Answers are written by Claude (Anthropic) from the retrieved text" };
    }
    return { text: "offline mode · quoting docs", kind: "warn", title: "No language model is available, so answers quote the best-matching passages" };
  }

  function setChip(chip, { text, kind, title }) {
    chip.hidden = false;
    chip.textContent = text;
    chip.className = `chip ${kind || ""}`.trim();
    chip.title = title;
    chip.setAttribute("aria-label", `${text}. ${title}`);
  }

  // -------------------------------------------------------------------------
  // Streaming chat with voice. Used by the docs chat and the per-project "Ask"
  // panel; both endpoints speak the same NDJSON event protocol.
  // -------------------------------------------------------------------------
  const KEEP_AUDIO_FOR = 10;

  const MESSAGE_HTML = `
    <div class="notices" role="status"></div>
    <div class="answer" aria-busy="true"><span class="typing" role="img" aria-label="Thinking"><i></i><i></i><i></i></span></div>
    <details class="sources" hidden><summary>Sources</summary><ol></ol></details>
    <div class="msg-foot">
      <span class="speaking-badge" hidden><span class="eq" aria-hidden="true"><i></i><i></i><i></i><i></i></span>Speaking</span>
      <div class="meta"></div>
      <div class="msg-actions">
        <button type="button" class="pill stop-audio" hidden title="Stop the audio; the text keeps streaming (Esc stops both)">
          <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true"><rect x="3" y="3" width="10" height="10" rx="1.5" fill="currentColor"/></svg>
          Stop audio
        </button>
        <button type="button" class="pill replay" hidden>
          <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true"><path d="M4 2.5v11l9-5.5z" fill="currentColor"/></svg>
          Replay
        </button>
      </div>
    </div>`;

  class ChatSession {
    // els: messages, empty, form, question, send, mic, voice, speed, speedValue, speak, clear
    // options: endpoint (string or function), onMetrics(metrics, clientFirstAudio), onTurnEnd()
    constructor(els, options) {
      this.els = els;
      this.options = options;
      this.history = [];
      this.controller = null;
      this.busy = false;
      this.current = null;
      this.kept = [];
      this.voices = [];
      player.subscribe((view) => { if (view.session === this) this.updateSpeaking(view); });
      this.wire();
    }

    setVoices(voices, defaultVoice) {
      if (!this.els.voice) return;
      this.els.voice.innerHTML = voices
        .map((v) => `<option value="${escapeHtml(v)}"${v === defaultVoice ? " selected" : ""}>${escapeHtml(v)}</option>`)
        .join("");
    }

    endpoint() {
      const { endpoint } = this.options;
      return typeof endpoint === "function" ? endpoint() : endpoint;
    }

    // Clears the conversation (and stops anything playing from it).
    reset() {
      this.stopEverything();
      this.history = [];
      const box = this.els.question;
      if (box.dataset.firstPlaceholder) box.placeholder = box.dataset.firstPlaceholder;
      this.kept = [];
      this.els.messages.querySelectorAll(".msg").forEach((node) => node.remove());
      if (this.els.empty) this.els.empty.hidden = false;
    }

    scrollToBottom() {
      this.els.messages.scrollTop = this.els.messages.scrollHeight;
    }

    autoGrow() {
      const q = this.els.question;
      q.style.height = "auto";
      q.style.height = `${Math.min(q.scrollHeight, 160)}px`;
    }

    setBusy(busy) {
      this.busy = busy;
      this.els.send.textContent = busy ? "Stop" : "Ask";
      this.els.send.title = busy ? "Stop this answer (Esc)" : "";
      this.els.send.classList.toggle("stop", busy);
    }

    addUserMessage(text) {
      if (this.els.empty) this.els.empty.hidden = true;
      const node = document.createElement("div");
      node.className = "msg user";
      node.textContent = text;
      this.els.messages.appendChild(node);
    }

    addAssistantMessage() {
      const node = document.createElement("article");
      node.className = "msg assistant";
      node.setAttribute("aria-label", "Answer");
      node.innerHTML = MESSAGE_HTML;
      this.els.messages.appendChild(node);
      this.scrollToBottom();
      const view = {
        session: this,
        root: node,
        answer: node.querySelector(".answer"),
        notices: node.querySelector(".notices"),
        sources: node.querySelector(".sources"),
        list: node.querySelector(".sources ol"),
        meta: node.querySelector(".meta"),
        badge: node.querySelector(".speaking-badge"),
        stopAudio: node.querySelector(".stop-audio"),
        replay: node.querySelector(".replay"),
        // Audio of this answer, kept for Replay: int16 chunks, or null once dropped to save memory.
        chunks: [],
        sampleRate: 24000,
        streaming: true,
        audioStarted: false,
        audioStopped: false,
      };
      view.stopAudio.addEventListener("click", () => this.stopAudio(view));
      view.replay.addEventListener("click", () => this.replay(view));
      return view;
    }

    // Shows "Speaking" and Stop audio while this message's audio plays, and Replay after.
    updateSpeaking(view) {
      const speaking =
        player.owner === view && (player.active || (view.streaming && view.audioStarted && !view.audioStopped));
      view.root.classList.toggle("speaking", speaking);
      view.badge.hidden = !speaking;
      view.stopAudio.hidden = !speaking;
      const hasAudio = Array.isArray(view.chunks) && view.chunks.length > 0;
      view.replay.hidden = speaking || view.streaming || (!hasAudio && view.chunks !== null);
      view.replay.disabled = !hasAudio;
      view.replay.title = hasAudio ? "Play this answer's audio again" : `Audio is only kept for the last ${KEEP_AUDIO_FOR} answers`;
      view.replay.setAttribute("aria-label", hasAudio ? "Replay this answer" : "Replay unavailable: audio no longer kept");
    }

    stopAudio(view) {
      if (view.streaming) view.audioStopped = true;
      if (player.owner === view) player.stop();
      this.updateSpeaking(view);
    }

    stopEverything() {
      if (this.current) this.current.audioStopped = true;
      if (player.owner && player.owner.session === this) player.stop();
      this.controller?.abort();
    }

    async replay(view) {
      if (!view.chunks || !view.chunks.length) return;
      // A replay replaces whatever is playing; an answer still streaming keeps its audio off.
      if (this.current && this.current !== view) this.current.audioStopped = true;
      await player.unlock();
      player.stop();
      if (!player.running) {
        this.addNotice(view, "Your browser is blocking sound on this page. Check the tab's sound settings and try again.");
        return;
      }
      // Replays are not measured: client metrics only describe live answers.
      for (const chunk of view.chunks) player.play(chunk, view.sampleRate, view);
    }

    keepAudio(view) {
      if (!view.chunks || !view.chunks.length) return;
      this.kept.push(view);
      while (this.kept.length > KEEP_AUDIO_FOR) {
        const old = this.kept.shift();
        old.chunks = null;
        this.updateSpeaking(old);
      }
    }

    renderAnswer(view, text) {
      view.answer.innerHTML = escapeHtml(text).replace(
        /\[(\d+)\]/g,
        (_, n) => `<button type="button" class="cite" data-n="${n}" title="Show source ${n}" aria-label="Source ${n}">${n}</button>`
      );
    }

    renderSources(view, items) {
      if (!items || !items.length) return;
      view.sources.hidden = false;
      view.list.innerHTML = items
        .map(
          (item) => `<li data-n="${item.n}">
            <div class="source-title">${escapeHtml(item.title)}</div>
            <div class="source-path">${escapeHtml(item.source)}</div>
            <div class="source-snippet">${escapeHtml(item.snippet)}</div>
          </li>`
        )
        .join("");
    }

    addNotice(view, message, kind = "") {
      const node = document.createElement("div");
      node.className = `notice ${kind}`;
      node.textContent = message;
      view.notices.appendChild(node);
    }

    // One compact line under the answer: "heard in X ms · LLM first token Y ms · done in Z s".
    renderMeta(view, metrics, clientFirstAudio) {
      const parts = [];
      if (clientFirstAudio !== null) parts.push(`<span class="heard">heard in <strong>${formatMs(clientFirstAudio)}</strong></span>`);
      else if (metrics.first_audio_ms != null) parts.push(`audio ready in ${formatMs(metrics.first_audio_ms)}, not played here`);
      if (metrics.llm_first_token_ms != null) {
        parts.push(`${metrics.llm === "extractive" ? "first words" : "LLM first token"} ${formatMs(metrics.llm_first_token_ms)}`);
      }
      parts.push(`done in ${formatSeconds(metrics.total_ms)}`);
      view.meta.innerHTML = parts.join(" · ");
      view.meta.title = "Measured from the moment you asked. “Heard” is timed in this browser and includes the network.";
    }

    async ask(question) {
      question = question.trim();
      if (!question || this.busy) return;
      const askedAt = performance.now();
      const speak = this.els.speak ? this.els.speak.checked : true;
      if (speak) player.unlock();
      player.stop();

      this.addUserMessage(question);
      const view = this.addAssistantMessage();
      this.current = view;
      this.els.question.value = "";
      this.autoGrow();
      this.setBusy(true);
      this.controller = new AbortController();

      let text = "";
      let turnId = null;
      let clientFirstAudio = null;
      let metrics = null;
      let failure = null;
      let renderPending = false;
      let mutedNoticeShown = false;
      const scheduleRender = () => {
        if (renderPending) return;
        renderPending = true;
        requestAnimationFrame(() => {
          renderPending = false;
          this.renderAnswer(view, text);
          this.scrollToBottom();
        });
      };

      const handle = (event) => {
        switch (event.type) {
          case "turn":
            turnId = event.turn_id;
            if (event.sample_rate) view.sampleRate = event.sample_rate;
            break;
          case "sources":
            this.renderSources(view, event.items);
            break;
          case "token":
            text += event.text;
            scheduleRender();
            break;
          case "audio": {
            const samples = PcmPlayer.decode(event.pcm);
            view.sampleRate = event.sample_rate;
            view.chunks.push(samples);
            if (!speak || view.audioStopped) break;
            if (player.running) {
              // Only audio scheduled on a running context counts as "heard".
              const heardAt = player.play(samples, event.sample_rate, view);
              if (clientFirstAudio === null) clientFirstAudio = heardAt - askedAt;
              view.audioStarted = true;
            } else if (!mutedNoticeShown) {
              // Autoplay is blocked until the page gets a click: don't schedule audio or record
              // a "heard" time that never happened.
              mutedNoticeShown = true;
              this.addNotice(view, "Your browser blocked sound for this answer. Use Replay when it finishes, or click anywhere on the page and ask again.");
            }
            break;
          }
          case "notice":
            this.addNotice(view, event.message);
            break;
          case "error":
            this.addNotice(view, `${event.stage === "tts" ? "Speech" : "Answer"} failed: ${event.message}`, "error");
            break;
          case "metrics":
            metrics = event;
            break;
        }
      };

      try {
        const response = await api(this.endpoint(), {
          method: "POST",
          body: JSON.stringify({
            question,
            voice: this.els.voice?.value || undefined,
            speed: this.els.speed ? Number(this.els.speed.value) : 1,
            history: this.history,
          }),
          signal: this.controller.signal,
        });
        if (!response.ok) {
          const message = await errorText(response, "");
          if (response.status === 429) failure = "The assistant is busy with another answer. Try again in a moment.";
          else if (response.status === 401) failure = "This assistant needs an API key. Reload the page to enter one.";
          else if (response.status === 400) failure = `The question was not accepted: ${message || "bad request"}.`;
          else if (response.status === 404) failure = "This project no longer exists on the server.";
          else failure = message || `Request failed (HTTP ${response.status}).`;
          return;
        }
        await readNdjson(response, handle);
      } catch (error) {
        if (error.name === "AbortError") {
          if (player.owner === view) player.stop();
          this.addNotice(view, "Stopped.");
        } else if (error instanceof SyntaxError) {
          this.addNotice(view, "The answer stream was garbled; try asking again.", "error");
        } else {
          this.addNotice(view, `Connection problem: ${error.message}. Check that the service is running and try again.`, "error");
        }
      } finally {
        this.setBusy(false);
        this.controller = null;
        if (this.current === view) this.current = null;
        view.streaming = false;
        view.answer.removeAttribute("aria-busy");
        if (failure) {
          view.answer.textContent = failure;
          view.answer.classList.add("error");
          announce(failure);
        } else {
          this.renderAnswer(view, text);
          if (!text && !view.notices.childElementCount) view.answer.textContent = "No answer was written.";
          announce(text ? `Answer: ${text.replace(/\s*\[\d+\]/g, "").trim()}` : view.notices.textContent || "No answer.");
        }
        this.keepAudio(view);
        this.updateSpeaking(view);
        if (metrics) {
          this.renderMeta(view, metrics, clientFirstAudio);
          this.options.onMetrics?.(metrics, clientFirstAudio);
          if (turnId && clientFirstAudio !== null) {
            await api("/v1/assistant/client-metrics", {
              method: "POST",
              body: JSON.stringify({ turn_id: turnId, first_audio_ms: clientFirstAudio }),
            }).catch(() => {});
          }
        }
        this.options.onTurnEnd?.();
        if (text) {
          this.history.push({ role: "user", content: question }, { role: "assistant", content: text });
          this.history = this.history.slice(-6);
          // Keep the box open and ready for a follow-up about this answer. The history above
          // goes with the next question, and the server searches with it too.
          const box = this.els.question;
          box.dataset.firstPlaceholder ??= box.placeholder;
          box.placeholder = "Ask a follow-up about this answer…";
          const active = document.activeElement;
          if (!active || active === document.body || active === this.els.send || this.els.form.contains(active)) {
            box.focus({ preventScroll: true });
          }
        }
      }
    }

    setupMic() {
      const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      const mic = this.els.mic;
      if (!Recognition || !mic) return;
      mic.hidden = false;
      let recognition = null;
      const setListening = (on) => {
        mic.classList.toggle("listening", on);
        mic.setAttribute("aria-pressed", String(on));
        mic.title = on ? "Listening… click to stop" : "Ask out loud";
      };
      // Send what was heard exactly once: when the user clicks stop, or when the browser ends
      // listening by itself after a pause.
      let sent = false;
      const send = () => {
        if (sent) return;
        sent = true;
        const heard = this.els.question.value.trim();
        if (heard) this.ask(heard);
      };
      mic.addEventListener("click", () => {
        if (recognition) {
          // Stop listening and answer immediately. Waiting for the recognizer's own end event
          // costs up to a second, and words it hasn't marked final yet (the end of the
          // sentence) would be dropped. abort() returns at once; the text box already holds
          // everything heard, final and interim.
          const current = recognition;
          recognition = null;
          setListening(false);
          current.onend = null;
          current.abort();
          send();
          return;
        }
        player.unlock();
        if (this.busy) this.controller?.abort();
        recognition = new Recognition();
        recognition.lang = navigator.language || "en-US";
        recognition.interimResults = true;
        sent = false;
        let finalText = "";
        recognition.onresult = (event) => {
          let interim = "";
          for (let i = event.resultIndex; i < event.results.length; i++) {
            const result = event.results[i];
            if (result.isFinal) finalText += result[0].transcript;
            else interim += result[0].transcript;
          }
          this.els.question.value = (finalText + interim).trim();
          this.autoGrow();
        };
        recognition.onend = () => {
          setListening(false);
          recognition = null;
          send();
        };
        recognition.onerror = () => {
          setListening(false);
          recognition = null;
        };
        this.els.question.value = "";
        setListening(true);
        recognition.start();
      });
    }

    wire() {
      const { els } = this;
      els.form.addEventListener("submit", (event) => {
        event.preventDefault();
        if (this.busy) {
          this.controller?.abort();
          return;
        }
        this.ask(els.question.value);
      });
      els.question.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && !event.shiftKey) {
          event.preventDefault();
          els.form.requestSubmit();
        }
      });
      els.question.addEventListener("input", () => this.autoGrow());
      // Esc stops both the audio and an answer that is still streaming.
      document.addEventListener("keydown", (event) => {
        if (event.key !== "Escape" || event.defaultPrevented) return;
        const mine = player.owner && player.owner.session === this && player.active;
        if (!this.busy && !mine) return;
        event.preventDefault();
        this.stopEverything();
      });
      els.messages.addEventListener("click", (event) => {
        const cite = event.target.closest(".cite");
        if (!cite) return;
        const message = cite.closest(".msg");
        const details = message.querySelector(".sources");
        details.open = true;
        let target = null;
        message.querySelectorAll(".sources li").forEach((li) => {
          const match = li.dataset.n === cite.dataset.n;
          li.classList.toggle("highlight", match);
          if (match) target = li;
        });
        target?.scrollIntoView({ block: "nearest", behavior: prefersReducedMotion() ? "auto" : "smooth" });
      });
      if (els.speed && els.speedValue) {
        els.speed.addEventListener("input", () => {
          els.speedValue.textContent = `${Number(els.speed.value).toFixed(2)}×`;
        });
      }
      els.clear?.addEventListener("click", () => this.reset());
      this.setupMic();
    }
  }

  window.OA = {
    api, errorText, readNdjson, PcmPlayer, PcmByteStream, player, ChatSession,
    escapeHtml, formatMs, formatSeconds, announce, copyText, download, prefersReducedMotion,
    storageGet, storageSet, describeEngine, describeModel, setChip, DEVICE_LABELS,
  };
})();
