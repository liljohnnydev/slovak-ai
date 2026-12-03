(() => {
  const MODEL_META = {
    stur: { name: "Štúr 1.0", auto: true },
    flash: { name: "Štúr Flash", auto: true }
  };

  let selectedModel = localStorage.getItem("slovak_ai_model") || "stur";
  if (!MODEL_META[selectedModel]) selectedModel = "stur";

  const DEFAULT_SETTINGS = { temperature: 0.5, maxTokens: 512, strictSlovak: true };
  let aiSettings = (() => {
    try {
      return { ...DEFAULT_SETTINGS, ...(JSON.parse(localStorage.getItem("slovak_ai_settings") || "{}") || {}) };
    } catch {
      return { ...DEFAULT_SETTINGS };
    }
  })();

  let sessionToken = localStorage.getItem("stur_session_token") || "";
  let currentUser = null;
  let activeChatId = null;

  const TOOL_LABELS = {
    stur: "Štúr 1.0",
    flash: "Štúr Flash",
    identity: "Štúr",
    lang_guard: "Slovenčina",
    inline_rag: "Zdroje",
    news: "Správy",
    search: "Web",
    wiki: "Wikipédia",
    weather: "Počasie",
    calc: "Výpočet",
    fetch_url: "Odkaz",
    proofread: "Pravopis",
    diktat: "Diktát",
    summarize: "Zhrnutie",
    chat: "Rozhovor"
  };

  const els = {
    healthDot: document.getElementById("healthDot"),
    healthLabel: document.getElementById("healthLabel"),
    versionPill: document.getElementById("versionPill"),
    sidebarToggleBtn: document.getElementById("sidebarToggleBtn"),
    chatSidebar: document.getElementById("chatSidebar"),
    sidebarNewChatBtn: document.getElementById("sidebarNewChatBtn"),
    sidebarChatsList: document.getElementById("sidebarChatsList"),
    sidebarAuthBtn: document.getElementById("sidebarAuthBtn"),
    authBtn: document.getElementById("authBtn"),
    authBtnLabel: document.getElementById("authBtnLabel"),
    authModal: document.getElementById("authModal"),
    closeAuthModal: document.getElementById("closeAuthModal"),
    authUsername: document.getElementById("authUsername"),
    authPasskey: document.getElementById("authPasskey"),
    authStatusMsg: document.getElementById("authStatusMsg"),
    authRegisterBtn: document.getElementById("authRegisterBtn"),
    authLoginBtn: document.getElementById("authLoginBtn"),
    authLogoutBtn: document.getElementById("authLogoutBtn"),
    devApiBtn: document.getElementById("devApiBtn"),
    devApiModal: document.getElementById("devApiModal"),
    closeDevApiModal: document.getElementById("closeDevApiModal"),
    devApiKeyBox: document.getElementById("devApiKeyBox"),
    copyApiKeyBtn: document.getElementById("copyApiKeyBtn"),
    rotateApiKeyBtn: document.getElementById("rotateApiKeyBtn"),
    devCurlCode: document.getElementById("devCurlCode"),
    settingsBtn: document.getElementById("settingsBtn"),
    settingsModal: document.getElementById("settingsModal"),
    closeSettingsModal: document.getElementById("closeSettingsModal"),
    settingTemp: document.getElementById("settingTemp"),
    settingTempVal: document.getElementById("settingTempVal"),
    settingMaxTokens: document.getElementById("settingMaxTokens"),
    settingMaxTokensVal: document.getElementById("settingMaxTokensVal"),
    settingStrictSk: document.getElementById("settingStrictSk"),
    resetSettingsBtn: document.getElementById("resetSettingsBtn"),
    saveSettingsBtn: document.getElementById("saveSettingsBtn"),
    themeToggle: document.getElementById("themeToggle"),
    clearBtn: document.getElementById("clearBtn"),
    emptyState: document.getElementById("emptyState"),
    thread: document.getElementById("thread"),
    workspace: document.getElementById("workspace"),
    chatForm: document.getElementById("chatForm"),
    promptInput: document.getElementById("promptInput"),
    modelPicker: document.getElementById("modelPicker"),
    modelPickerBtn: document.getElementById("modelPickerBtn"),
    modelPickerMenu: document.getElementById("modelPickerMenu"),
    modelPickerIcon: document.getElementById("modelPickerIcon"),
    modelPickerName: document.getElementById("modelPickerName"),
    routeBadge: document.getElementById("routeBadge"),
    metricsBadge: document.getElementById("metricsBadge"),
    sendBtn: document.getElementById("sendBtn"),
    stopBtn: document.getElementById("stopBtn")
  };

  let activeAbort = null;
  let chatHistory = [];
  let lastToolUsed = null;

  function normAscii(str) {
    return str.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().trim();
  }

  function predictAutoTool(query) {
    const q = query.trim();
    if (!q) return "chat";
    const qa = normAscii(q).replace(/[?!.,]+$/, "");
    if (/https?:\/\/\S+/i.test(q)) return "fetch_url";
    if (/(spravy|novinky|aktuality)/.test(qa)) return "news";
    if (/(pocasie|predpoved|teplota|stupnov|prsat|snezit|vietor)/.test(qa)) return "weather";
    if (/^(vypocitaj|kolko je|spocitaj)\b/.test(qa) || /\b(eur|usd|czk)\b.*\b(na|do)\b.*\b(eur|usd|czk)\b/.test(qa)) return "calc";
    if (/(oprav|pravopis|diakritik|ypsilon|i\/y|gramatik|skontroluj)/.test(qa)) return "proofread";
    if (/(diktat|doplnovac|vybrane slova)/.test(qa)) return "diktat";
    if (/(zhrn|sumariz|skrat)/.test(qa)) return "summarize";
    if (/(kto je |kto bol |co je |vysvetli|definici|wikipedia)/.test(qa)) return "wiki";
    return "chat";
  }

  function updateRouteBadge() {
    const meta = MODEL_META[selectedModel] || MODEL_META.stur;
    const predicted = predictAutoTool(els.promptInput.value);
    els.routeBadge.textContent = els.promptInput.value.trim() ? `${meta.name} → ${TOOL_LABELS[predicted] || "Rozhovor"}` : meta.name;
  }

  function applyModelSelection(modelKey) {
    if (!MODEL_META[modelKey]) return;
    selectedModel = modelKey;
    localStorage.setItem("slovak_ai_model", modelKey);
    const meta = MODEL_META[modelKey];
    if (els.modelPickerName) els.modelPickerName.textContent = meta.name;
    if (els.modelPickerMenu) {
      for (const opt of els.modelPickerMenu.querySelectorAll(".model-option")) {
        const isMe = opt.dataset.model === modelKey;
        opt.classList.toggle("is-active", isMe);
        opt.setAttribute("aria-selected", String(isMe));
        if (isMe && els.modelPickerIcon) {
          const svg = opt.querySelector(".mo-icon svg");
          if (svg) els.modelPickerIcon.innerHTML = svg.outerHTML;
        }
      }
      els.modelPickerMenu.hidden = true;
    }
    if (els.modelPickerBtn) els.modelPickerBtn.setAttribute("aria-expanded", "false");
    updateRouteBadge();
  }

  function initTheme() {
    const saved = localStorage.getItem("slovak_ai_theme");
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    applyTheme(saved || (prefersDark ? "dark" : "light"));
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("slovak_ai_theme", theme);
  }

  function autoResize() {
    els.promptInput.style.height = "auto";
    els.promptInput.style.height = Math.min(els.promptInput.scrollHeight, 150) + "px";
  }

  async function checkHealth() {
    try {
      const res = await fetch("/v1/health");
      if (!res.ok) throw new Error();
      const data = await res.json();
      els.healthDot.classList.remove("is-offline");
      els.healthDot.classList.add("is-online");
      els.healthLabel.textContent = data.llama_ready ? "Online" : "Režim prípravy";
      if (data.version && els.versionPill) els.versionPill.textContent = `v${data.version}`;
    } catch {
      els.healthDot.classList.remove("is-online");
      els.healthDot.classList.add("is-offline");
      els.healthLabel.textContent = "Offline";
    }
  }

  function escHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function safeUrl(u) {
    return /^https?:\/\//i.test(u) ? u : "";
  }

  function formatInline(escaped, sourcesById) {
    const codeTokens = [];
    let txt = escaped.replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = codeTokens.length;
      codeTokens.push(`<code>${code}</code>`);
      return `@@CODE_${idx}@@`;
    });

    // No image rendering: turn markdown images into clean text links
    txt = txt.replace(/!\[([^\]]*)\]\((https?:\/\/[^\s)]+)\)/g, (_, alt, url) => {
      const clean = safeUrl(url);
      return clean ? `<a class="md-link" href="${clean}" target="_blank" rel="noopener noreferrer">${alt || "Odkaz"}</a>` : (alt || "");
    });

    txt = txt.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
      const clean = safeUrl(url);
      return clean ? `<a class="md-link" href="${clean}" target="_blank" rel="noopener noreferrer">${label}</a>` : label;
    });

    txt = txt.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    txt = txt.replace(/__([^_]+)__/g, "<strong>$1</strong>");
    txt = txt.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    txt = txt.replace(/~~([^~]+)~~/g, "<del>$1</del>");

    txt = txt.replace(/\[(\d+)\]/g, (full, num) => {
      const src = sourcesById.get(num);
      if (!src || !safeUrl(src.url)) return full;
      return `<a class="cite-link" href="${safeUrl(src.url)}" target="_blank" rel="noopener noreferrer" title="${escHtml(src.title || src.domain)}">${full}</a>`;
    });

    return txt.replace(/@@CODE_(\d+)@@/g, (_, idx) => codeTokens[Number(idx)] || "");
  }

  function renderMarkdown(container, rawText, sources) {
    const sourcesById = new Map((sources || []).map((s) => [String(s.id), s]));
    const blocks = [];
    const fencedRe = /```([a-zA-Z0-9_-]*)\r?\n([\s\S]*?)```/g;
    let last = 0;
    let match;
    while ((match = fencedRe.exec(rawText)) !== null) {
      if (match.index > last) blocks.push({ type: "md", text: rawText.slice(last, match.index) });
      blocks.push({ type: "code", lang: match[1] || "text", text: match[2] });
      last = fencedRe.lastIndex;
    }
    if (last < rawText.length) blocks.push({ type: "md", text: rawText.slice(last) });

    let htmlOut = "";
    for (const blk of blocks) {
      if (blk.type === "code") {
        htmlOut += `<pre data-lang="${escHtml(blk.lang)}"><code>${escHtml(blk.text)}</code></pre>`;
        continue;
      }
      const lines = escHtml(blk.text).split(/\r?\n/);
      let inUl = false;
      let inOl = false;
      let inTable = false;
      const closeLists = () => {
        if (inUl) { htmlOut += "</ul>"; inUl = false; }
        if (inOl) { htmlOut += "</ol>"; inOl = false; }
      };
      const closeTable = () => {
        if (inTable) { htmlOut += "</tbody></table></div>"; inTable = false; }
      };

      for (let i = 0; i < lines.length; i++) {
        const line = lines[i].trim();
        if (!line) { closeLists(); closeTable(); continue; }

        // Markdown table detection
        if (line.startsWith("|") && line.endsWith("|")) {
          closeLists();
          const cells = line.slice(1, -1).split("|").map((c) => c.trim());
          const nextLine = (lines[i + 1] || "").trim();
          if (!inTable && /^\|[\s:-]+(\|[\s:-]+)*\|$/.test(nextLine)) {
            htmlOut += `<div class="table-wrap"><table><thead><tr>${cells.map((c) => `<th>${formatInline(c, sourcesById)}</th>`).join("")}</tr></thead><tbody>`;
            inTable = true;
            i += 1; // skip separator row
            continue;
          }
          if (inTable) {
            htmlOut += `<tr>${cells.map((c) => `<td>${formatInline(c, sourcesById)}</td>`).join("")}</tr>`;
            continue;
          }
        } else {
          closeTable();
        }

        const hm = /^(#{1,4})\s+(.+)$/.exec(line);
        if (hm) {
          closeLists();
          const lvl = hm[1].length;
          htmlOut += `<h${lvl}>${formatInline(hm[2], sourcesById)}</h${lvl}>`;
          continue;
        }
        if (/^---+$/.test(line)) { closeLists(); htmlOut += "<hr/>"; continue; }
        if (line.startsWith("&gt; ")) {
          closeLists();
          htmlOut += `<blockquote>${formatInline(line.slice(5), sourcesById)}</blockquote>`;
          continue;
        }
        const ulm = /^[-*]\s+(.+)$/.exec(line);
        if (ulm) {
          if (inOl) { htmlOut += "</ol>"; inOl = false; }
          if (!inUl) { htmlOut += "<ul>"; inUl = true; }
          htmlOut += `<li>${formatInline(ulm[1], sourcesById)}</li>`;
          continue;
        }
        const olm = /^\d+\.\s+(.+)$/.exec(line);
        if (olm) {
          if (inUl) { htmlOut += "</ul>"; inUl = false; }
          if (!inOl) { htmlOut += "<ol>"; inOl = true; }
          htmlOut += `<li>${formatInline(olm[1], sourcesById)}</li>`;
          continue;
        }
        closeLists();
        htmlOut += `<p>${formatInline(line, sourcesById)}</p>`;
      }
      closeLists();
      closeTable();
    }

    container.innerHTML = htmlOut.replace(/<p><\/p>/g, "");
    for (const pre of container.querySelectorAll("pre")) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "code-copy-btn";
      btn.textContent = "Kopírovať";
      btn.addEventListener("click", async () => {
        const code = pre.querySelector("code")?.textContent || "";
        try {
          await navigator.clipboard.writeText(code);
          btn.textContent = "Skopírované";
          setTimeout(() => { btn.textContent = "Kopírovať"; }, 1400);
        } catch {}
      });
      pre.appendChild(btn);
    }
  }

  function createTurn(query, initialTool) {
    els.emptyState.hidden = true;
    els.thread.hidden = false;

    const turn = document.createElement("article");
    turn.className = "turn anim-fade-up";

    const userRow = document.createElement("div");
    userRow.className = "user-row";
    const userBubble = document.createElement("div");
    userBubble.className = "user-bubble";
    userBubble.textContent = query;
    userRow.appendChild(userBubble);

    const aRow = document.createElement("div");
    aRow.className = "assistant-row";

    const spark = document.createElement("div");
    spark.className = "avatar-spark is-working";
    spark.innerHTML = `<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor"><path d="M12 2L14.6 9.4L22 12L14.6 14.6L12 22L9.4 14.6L2 12L9.4 9.4Z"/></svg>`;

    const col = document.createElement("div");
    col.className = "assistant-col";

    const thoughtWrap = document.createElement("div");
    thoughtWrap.className = "thought-wrap";

    const thoughtToggle = document.createElement("button");
    thoughtToggle.type = "button";
    thoughtToggle.className = "thought-toggle";
    thoughtToggle.setAttribute("aria-expanded", "false");

    const spinner = document.createElement("span");
    spinner.className = "mini-spinner";
    const toolBadge = document.createElement("span");
    toolBadge.className = "tool-chip";
    toolBadge.textContent = TOOL_LABELS[initialTool] || "Štúr";
    const statusLabel = document.createElement("span");
    statusLabel.className = "status-label";
    statusLabel.textContent = "Premýšľam...";
    const timerSpan = document.createElement("span");
    timerSpan.className = "thought-timer";
    timerSpan.textContent = "0.0s";
    const chevron = document.createElement("span");
    chevron.className = "thought-chevron";
    chevron.textContent = "▾";

    thoughtToggle.append(spinner, toolBadge, statusLabel, timerSpan, chevron);

    const thoughtPanel = document.createElement("div");
    thoughtPanel.className = "thought-panel";
    thoughtPanel.hidden = true;

    thoughtToggle.addEventListener("click", () => {
      const open = thoughtPanel.hidden;
      thoughtPanel.hidden = !open;
      thoughtToggle.setAttribute("aria-expanded", String(open));
      chevron.textContent = open ? "▴" : "▾";
    });
    thoughtWrap.append(thoughtToggle, thoughtPanel);

    const progressTrack = document.createElement("div");
    progressTrack.className = "work-progress";
    progressTrack.innerHTML = `<div class="work-progress-bar"></div>`;

    const sourcesRow = document.createElement("div");
    sourcesRow.className = "sources-row";
    sourcesRow.hidden = true;

    const body = document.createElement("div");
    body.className = "msg-body is-streaming";
    body.hidden = true;

    const actions = document.createElement("div");
    actions.className = "msg-actions";
    actions.hidden = true;
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "copy-btn";
    copyBtn.textContent = "Kopírovať";
    actions.append(copyBtn);

    col.append(thoughtWrap, progressTrack, sourcesRow, body, actions);
    aRow.append(spark, col);
    turn.append(userRow, aRow);
    els.thread.appendChild(turn);
    els.workspace.scrollTop = els.workspace.scrollHeight;

    return { spark, spinner, toolBadge, statusLabel, timerSpan, thoughtToggle, thoughtPanel, progressTrack, sourcesRow, body, actions, copyBtn, stepCount: 0 };
  }

  function addThoughtStep(ui, text, startedAt) {
    if (!text) return;
    ui.stepCount += 1;
    const sec = ((performance.now() - startedAt) / 1000).toFixed(2);
    const row = document.createElement("div");
    row.className = "thought-step";
    const b = document.createElement("span");
    b.className = "thought-step-bullet";
    b.textContent = "✓";
    const tm = document.createElement("span");
    tm.className = "thought-step-time";
    tm.textContent = `+${sec}s`;
    const msg = document.createElement("span");
    msg.innerHTML = escHtml(text).replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    row.append(b, tm, msg);
    ui.thoughtPanel.appendChild(row);
  }

  function renderSources(sourcesRow, sources) {
    if (!sources || !sources.length) return;
    sourcesRow.innerHTML = "";
    sourcesRow.hidden = false;
    for (const src of sources) {
      if (!safeUrl(src.url)) continue;
      const pill = document.createElement("a");
      pill.className = "source-pill" + (src.is_sk ? " is-sk" : "");
      pill.href = src.url;
      pill.target = "_blank";
      pill.rel = "noopener noreferrer";
      pill.title = src.title || src.url;
      const idx = document.createElement("strong");
      idx.textContent = `[${src.id}]`;
      const domain = document.createElement("span");
      domain.className = "src-domain";
      domain.textContent = src.domain;
      pill.append(idx, domain);
      sourcesRow.appendChild(pill);
    }
  }

  function setBusy(busy) {
    els.sendBtn.disabled = busy;
    els.stopBtn.hidden = !busy;
  }

  async function saveCurrentChatToServer() {
    if (!sessionToken || !chatHistory.length) return;
    const title = (chatHistory[0]?.content || "Rozhovor").slice(0, 60);
    try {
      const r = await fetch("/v1/chats", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Session-Token": sessionToken },
        body: JSON.stringify({ id: activeChatId, title, model: selectedModel, messages: chatHistory })
      });
      if (r.ok) {
        const d = await r.json();
        activeChatId = d.id;
        refreshChatsSidebar();
      }
    } catch {}
  }

  async function submitPrompt(rawQuery) {
    const query = rawQuery.trim();
    if (!query || activeAbort) return;

    const selectedMode = selectedModel;
    const predictedTool = predictAutoTool(query);
    const ui = createTurn(query, predictedTool);

    els.promptInput.value = "";
    autoResize();
    updateRouteBadge();
    if (window.innerWidth <= 768) els.promptInput.blur();

    activeAbort = new AbortController();
    setBusy(true);
    els.metricsBadge.textContent = "pracujem...";

    const startedAt = performance.now();
    const timerHandle = setInterval(() => {
      ui.timerSpan.textContent = `${((performance.now() - startedAt) / 1000).toFixed(1)}s`;
    }, 150);

    let sources = [];
    let searchMs = 0;
    let resolvedTool = predictedTool;
    let accumulated = "";
    let lastTokS = 0;
    let totalTokens = 0;

    ui.copyBtn.addEventListener("click", async () => {
      if (!accumulated) return;
      try {
        await navigator.clipboard.writeText(accumulated);
        ui.copyBtn.textContent = "Skopírované";
        setTimeout(() => { ui.copyBtn.textContent = "Kopírovať"; }, 1600);
      } catch {}
    });

    try {
      const historySlice = chatHistory.slice(-8).map((h) => ({ role: h.role, content: h.content.slice(0, 1200), tool: h.tool || null }));
      const res = await fetch("/v1/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          mode: selectedMode,
          history: historySlice,
          max_tokens: Number(aiSettings.maxTokens || 512),
          temperature: predictedTool === "proofread" ? 0.15 : Number(aiSettings.temperature ?? 0.5),
          strict_slovak: Boolean(aiSettings.strictSlovak)
        }),
        signal: activeAbort.signal
      });
      if (!res.ok) throw new Error((await res.text()) || `HTTP ${res.status}`);

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split(/\r?\n\r?\n/);
        buffer = frames.pop() || "";

        for (const frame of frames) {
          if (!frame.trim()) continue;
          let eventType = "message";
          const dataLines = [];
          for (const line of frame.split(/\r?\n/)) {
            if (line.startsWith("event:")) eventType = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
          }
          if (!dataLines.length) continue;
          let payload;
          try { payload = JSON.parse(dataLines.join("\n")); } catch { continue; }

          if (eventType === "status") {
            if (payload.tool) { resolvedTool = payload.tool; ui.toolBadge.textContent = TOOL_LABELS[payload.tool] || payload.tool; }
            if (payload.label) { ui.statusLabel.textContent = payload.label; els.metricsBadge.textContent = payload.label; }
            if (payload.thought) addThoughtStep(ui, payload.thought, startedAt);
          } else if (eventType === "meta") {
            sources = payload.sources || [];
            searchMs = Number(payload.search_ms || 0);
            if (payload.tool) { resolvedTool = payload.tool; ui.toolBadge.textContent = TOOL_LABELS[payload.tool] || payload.tool; }
            renderSources(ui.sourcesRow, sources);
          } else if (eventType === "token") {
            if (ui.body.hidden) { ui.progressTrack.hidden = true; ui.body.hidden = false; }
            accumulated += payload.text || "";
            lastTokS = Number(payload.tok_s || 0);
            totalTokens = Number(payload.tokens || 0);
            renderMarkdown(ui.body, accumulated, sources);
            els.metricsBadge.textContent = `${lastTokS.toFixed(1)} tok/s` + (searchMs > 0 ? ` · ${searchMs} ms` : "");
            els.workspace.scrollTop = els.workspace.scrollHeight;
          } else if (eventType === "verified") {
            accumulated = payload.text || accumulated;
            renderMarkdown(ui.body, accumulated, sources);
          } else if (eventType === "done") {
            if (payload.tool) resolvedTool = payload.tool;
            lastToolUsed = resolvedTool;
            if (accumulated.trim()) {
              chatHistory.push({ role: "user", content: query, tool: resolvedTool });
              chatHistory.push({ role: "assistant", content: accumulated, tool: resolvedTool });
              if (chatHistory.length > 20) chatHistory = chatHistory.slice(-20);
              saveCurrentChatToServer();
            }
            lastTokS = Number(payload.tok_s || lastTokS);
            totalTokens = Number(payload.tokens || totalTokens);
            const totalSec = ((performance.now() - startedAt) / 1000).toFixed(1);
            ui.statusLabel.textContent = `Postup (${ui.stepCount} krokov · ${totalSec}s)`;
            ui.timerSpan.textContent = `${totalTokens} tok` + (searchMs > 0 ? ` · ${searchMs} ms` : "");
            els.metricsBadge.textContent = `${lastTokS.toFixed(1)} tok/s`;
            ui.actions.hidden = false;
          } else if (eventType === "error") {
            throw new Error(payload.message || "Chyba generovania");
          }
        }
      }
    } catch (err) {
      ui.body.hidden = false;
      if (err.name === "AbortError") {
        ui.statusLabel.textContent = "Zastavené";
      } else {
        const errBox = document.createElement("div");
        errBox.className = "msg-error";
        errBox.textContent = `Chyba: ${err.message}`;
        ui.body.appendChild(errBox);
        ui.statusLabel.textContent = "Chyba";
        els.metricsBadge.textContent = "chyba";
      }
    } finally {
      clearInterval(timerHandle);
      ui.spark.classList.remove("is-working");
      ui.spinner.hidden = true;
      ui.progressTrack.hidden = true;
      ui.body.classList.remove("is-streaming");
      activeAbort = null;
      setBusy(false);
    }
  }

  // Auth, Saved Chats & Dev API
  async function refreshAuthState() {
    if (!sessionToken) {
      currentUser = null;
      if (els.authBtnLabel) els.authBtnLabel.textContent = "Prihlásiť";
      if (els.sidebarAuthBtn) els.sidebarAuthBtn.textContent = "Prihlásiť sa (Passkey)";
      if (els.authLogoutBtn) els.authLogoutBtn.hidden = true;
      if (els.devApiKeyBox) els.devApiKeyBox.value = "Prihláste sa pre zobrazenie kľúča";
      refreshChatsSidebar();
      return;
    }
    try {
      const r = await fetch("/v1/auth/me", { headers: { "X-Session-Token": sessionToken } });
      const d = await r.json();
      if (d.authenticated) {
        currentUser = d;
        if (els.authBtnLabel) els.authBtnLabel.textContent = d.username;
        if (els.sidebarAuthBtn) els.sidebarAuthBtn.textContent = `Účet: ${d.username}`;
        if (els.authLogoutBtn) els.authLogoutBtn.hidden = false;
        if (els.devApiKeyBox) els.devApiKeyBox.value = d.api_key || "";
        if (els.devCurlCode && d.api_key) {
          els.devCurlCode.textContent = `curl -X POST https://ai.liljohnny.xyz/v1/dev/chat/completions \\\n  -H "Authorization: Bearer ${d.api_key}" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"stur-1.0","messages":[{"role":"user","content":"Ahoj Štúr, vysvetli vybrané slová po B."}]}'`;
        }
      } else {
        sessionToken = "";
        localStorage.removeItem("stur_session_token");
        currentUser = null;
      }
    } catch {}
    refreshChatsSidebar();
  }

  async function refreshChatsSidebar() {
    if (!els.sidebarChatsList) return;
    if (!sessionToken) {
      els.sidebarChatsList.innerHTML = `<div class="sidebar-empty">Prihláste sa pre ukladanie rozhovorov.</div>`;
      return;
    }
    try {
      const r = await fetch("/v1/chats", { headers: { "X-Session-Token": sessionToken } });
      if (!r.ok) return;
      const d = await r.json();
      const items = d.items || [];
      if (!items.length) {
        els.sidebarChatsList.innerHTML = `<div class="sidebar-empty">Zatiaľ nemáte uložené rozhovory.</div>`;
        return;
      }
      els.sidebarChatsList.innerHTML = "";
      for (const ch of items) {
        const row = document.createElement("div");
        row.className = "sidebar-chat-item" + (ch.id === activeChatId ? " is-active" : "");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sidebar-chat-link";
        btn.textContent = ch.title;
        btn.addEventListener("click", () => loadSavedChat(ch.id));
        const del = document.createElement("button");
        del.type = "button";
        del.className = "sidebar-chat-del";
        del.textContent = "×";
        del.title = "Vymazať";
        del.addEventListener("click", async (e) => {
          e.stopPropagation();
          await fetch(`/v1/chats/${ch.id}`, { method: "DELETE", headers: { "X-Session-Token": sessionToken } });
          if (activeChatId === ch.id) startNewChat();
          else refreshChatsSidebar();
        });
        row.append(btn, del);
        els.sidebarChatsList.appendChild(row);
      }
    } catch {}
  }

  async function loadSavedChat(chatId) {
    if (!sessionToken) return;
    const r = await fetch(`/v1/chats/${chatId}`, { headers: { "X-Session-Token": sessionToken } });
    if (!r.ok) return;
    const d = await r.json();
    activeChatId = d.id;
    chatHistory = d.messages || [];
    els.thread.innerHTML = "";
    els.emptyState.hidden = chatHistory.length > 0;
    els.thread.hidden = chatHistory.length === 0;
    for (let i = 0; i < chatHistory.length; i += 2) {
      const u = chatHistory[i];
      const a = chatHistory[i + 1];
      if (!u) continue;
      const ui = createTurn(u.content, u.tool || "chat");
      ui.spark.classList.remove("is-working");
      ui.spinner.hidden = true;
      ui.progressTrack.hidden = true;
      ui.body.hidden = false;
      ui.body.classList.remove("is-streaming");
      ui.statusLabel.textContent = "Uložená odpoveď";
      ui.timerSpan.textContent = "";
      if (a) {
        renderMarkdown(ui.body, a.content, []);
        ui.actions.hidden = false;
        ui.copyBtn.addEventListener("click", async () => {
          await navigator.clipboard.writeText(a.content);
        });
      }
    }
    refreshChatsSidebar();
  }

  function startNewChat() {
    if (activeAbort) activeAbort.abort();
    activeChatId = null;
    chatHistory = [];
    lastToolUsed = null;
    els.thread.innerHTML = "";
    els.thread.hidden = true;
    els.emptyState.hidden = false;
    els.metricsBadge.textContent = "pripravený";
    updateRouteBadge();
    refreshChatsSidebar();
  }

  function bindBackdropClose(modalEl) {
    if (!modalEl) return;
    let down = false;
    modalEl.addEventListener("pointerdown", (e) => { down = e.target === modalEl; });
    modalEl.addEventListener("click", (e) => {
      if (down && e.target === modalEl) modalEl.hidden = true;
      down = false;
    });
  }
  bindBackdropClose(els.authModal);
  bindBackdropClose(els.devApiModal);
  bindBackdropClose(els.settingsModal);

  els.themeToggle.addEventListener("click", () => {
    applyTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");
  });
  els.clearBtn.addEventListener("click", startNewChat);
  if (els.sidebarNewChatBtn) els.sidebarNewChatBtn.addEventListener("click", startNewChat);
  if (els.sidebarToggleBtn && els.chatSidebar) {
    els.sidebarToggleBtn.addEventListener("click", () => {
      els.chatSidebar.hidden = !els.chatSidebar.hidden;
    });
  }
  els.stopBtn.addEventListener("click", () => { if (activeAbort) activeAbort.abort(); });

  els.promptInput.addEventListener("input", () => { autoResize(); updateRouteBadge(); });
  if (els.modelPickerBtn && els.modelPickerMenu) {
    els.modelPickerBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = els.modelPickerMenu.hidden;
      els.modelPickerMenu.hidden = !willOpen;
      els.modelPickerBtn.setAttribute("aria-expanded", String(willOpen));
    });
    for (const opt of els.modelPickerMenu.querySelectorAll(".model-option")) {
      opt.addEventListener("click", () => applyModelSelection(opt.dataset.model));
    }
    document.addEventListener("click", (e) => {
      if (!els.modelPickerMenu.hidden && els.modelPicker && !els.modelPicker.contains(e.target)) {
        els.modelPickerMenu.hidden = true;
        els.modelPickerBtn.setAttribute("aria-expanded", "false");
      }
    });
  }
  applyModelSelection(selectedModel);

  els.promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submitPrompt(els.promptInput.value); }
  });
  els.chatForm.addEventListener("submit", (e) => { e.preventDefault(); submitPrompt(els.promptInput.value); });

  const openAuth = () => { els.authStatusMsg.textContent = ""; els.authModal.hidden = false; };
  if (els.authBtn) els.authBtn.addEventListener("click", openAuth);
  if (els.sidebarAuthBtn) els.sidebarAuthBtn.addEventListener("click", openAuth);
  if (els.closeAuthModal) els.closeAuthModal.addEventListener("click", () => { els.authModal.hidden = true; });

  async function doAuth(endpoint) {
    const username = els.authUsername.value.trim();
    const passkey = els.authPasskey.value;
    els.authStatusMsg.textContent = "Overujem...";
    try {
      const r = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, passkey })
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || "Chyba prihlásenia");
      sessionToken = d.token;
      localStorage.setItem("stur_session_token", sessionToken);
      els.authPasskey.value = "";
      els.authModal.hidden = true;
      await refreshAuthState();
    } catch (err) {
      els.authStatusMsg.textContent = err.message;
    }
  }
  if (els.authLoginBtn) els.authLoginBtn.addEventListener("click", () => doAuth("/v1/auth/login"));
  if (els.authRegisterBtn) els.authRegisterBtn.addEventListener("click", () => doAuth("/v1/auth/register"));
  if (els.authLogoutBtn) {
    els.authLogoutBtn.addEventListener("click", async () => {
      await fetch("/v1/auth/logout", { method: "POST", headers: { "X-Session-Token": sessionToken } });
      sessionToken = "";
      localStorage.removeItem("stur_session_token");
      els.authModal.hidden = true;
      startNewChat();
      refreshAuthState();
    });
  }

  if (els.devApiBtn) els.devApiBtn.addEventListener("click", () => { els.devApiModal.hidden = false; });
  if (els.closeDevApiModal) els.closeDevApiModal.addEventListener("click", () => { els.devApiModal.hidden = true; });
  if (els.copyApiKeyBtn) {
    els.copyApiKeyBtn.addEventListener("click", async () => {
      if (currentUser?.api_key) {
        await navigator.clipboard.writeText(currentUser.api_key);
        els.copyApiKeyBtn.textContent = "Skopírované";
        setTimeout(() => { els.copyApiKeyBtn.textContent = "Kopírovať"; }, 1400);
      }
    });
  }
  if (els.rotateApiKeyBtn) {
    els.rotateApiKeyBtn.addEventListener("click", async () => {
      if (!sessionToken) return;
      const r = await fetch("/v1/auth/apikey", { method: "POST", headers: { "X-Session-Token": sessionToken } });
      if (r.ok) refreshAuthState();
    });
  }

  if (els.settingsBtn) {
    els.settingsBtn.addEventListener("click", () => {
      els.settingTemp.value = String(aiSettings.temperature);
      els.settingTempVal.textContent = Number(aiSettings.temperature).toFixed(2);
      els.settingMaxTokens.value = String(aiSettings.maxTokens);
      els.settingMaxTokensVal.textContent = String(aiSettings.maxTokens);
      els.settingStrictSk.checked = Boolean(aiSettings.strictSlovak);
      els.settingsModal.hidden = false;
    });
  }
  if (els.closeSettingsModal) els.closeSettingsModal.addEventListener("click", () => { els.settingsModal.hidden = true; });
  if (els.settingTemp) els.settingTemp.addEventListener("input", () => { els.settingTempVal.textContent = Number(els.settingTemp.value).toFixed(2); });
  if (els.settingMaxTokens) els.settingMaxTokens.addEventListener("input", () => { els.settingMaxTokensVal.textContent = els.settingMaxTokens.value; });
  if (els.saveSettingsBtn) {
    els.saveSettingsBtn.addEventListener("click", () => {
      aiSettings = { temperature: Number(els.settingTemp.value), maxTokens: Number(els.settingMaxTokens.value), strictSlovak: els.settingStrictSk.checked };
      localStorage.setItem("slovak_ai_settings", JSON.stringify(aiSettings));
      els.settingsModal.hidden = true;
    });
  }
  if (els.resetSettingsBtn) {
    els.resetSettingsBtn.addEventListener("click", () => {
      aiSettings = { ...DEFAULT_SETTINGS };
      localStorage.setItem("slovak_ai_settings", JSON.stringify(aiSettings));
      els.settingsBtn.click();
    });
  }

  initTheme();
  updateRouteBadge();
  checkHealth();
  refreshAuthState();
})();
