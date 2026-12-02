(() => {
  const MODEL_META = {
    flash: { name: "Slovak Flash", auto: true },
    stur: { name: "Štúr 1.0", auto: true },
    agent: { name: "Štúr Agentic", auto: false, badge: "Agentic (36 nástrojov)" },
    research: { name: "Deep Research", auto: false, badge: "Deep Research" },
    kamarat: { name: "Parťák", auto: false, badge: "Ľudský pokec" },
    kodek: { name: "Kodér & GitHub", auto: false, badge: "Kód & GitHub" }
  };

  let selectedModel = localStorage.getItem("slovak_ai_model") || "flash";
  if (!MODEL_META[selectedModel]) selectedModel = "flash";

  const DEFAULT_SETTINGS = {
    temperature: 0.3,
    maxTokens: 440,
    requireApproval: false,
    strictSlovak: true
  };
  let aiSettings = (() => {
    try {
      return { ...DEFAULT_SETTINGS, ...(JSON.parse(localStorage.getItem("slovak_ai_settings") || "{}") || {}) };
    } catch {
      return { ...DEFAULT_SETTINGS };
    }
  })();
  let allToolsCatalog = [];
  let enabledTools = (() => {
    try {
      const saved = JSON.parse(localStorage.getItem("slovak_ai_enabled_tools") || "null");
      return Array.isArray(saved) ? new Set(saved) : null;
    } catch {
      return null;
    }
  })();

  const TOOL_LABELS = {
    research: "Deep Research",
    agent: "Agentic",
    dev_container: "Dev Sandbox",
    stur: "Štúr 1.0",
    flash: "Slovak Flash",
    kamarat: "Parťák",
    kodek: "Kodér",
    identity: "Slovak AI",
    lang_guard: "Len slovenčina",
    inline_rag: "Zdroje",
    news: "Správy",
    media: "Obrázky/GIF",
    search: "Web",
    wiki: "Wikipédia",
    weather: "Počasie",
    calc: "Kalkulačka",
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
    trainingStrip: document.getElementById("trainingStrip"),
    trainingLabel: document.getElementById("trainingLabel"),
    trainingPct: document.getElementById("trainingPct"),
    trainingBarFill: document.getElementById("trainingBarFill"),
    trainBtn: document.getElementById("trainBtn"),
    toolsBtn: document.getElementById("toolsBtn"),
    settingsBtn: document.getElementById("settingsBtn"),
    toolsModal: document.getElementById("toolsModal"),
    closeToolsModal: document.getElementById("closeToolsModal"),
    toolsGrid: document.getElementById("toolsGrid"),
    previewsList: document.getElementById("previewsList"),
    requireApprovalChk: document.getElementById("requireApprovalChk"),
    enableAllToolsBtn: document.getElementById("enableAllToolsBtn"),
    refreshPreviewsBtn: document.getElementById("refreshPreviewsBtn"),
    settingsModal: document.getElementById("settingsModal"),
    closeSettingsModal: document.getElementById("closeSettingsModal"),
    settingTemp: document.getElementById("settingTemp"),
    settingTempVal: document.getElementById("settingTempVal"),
    settingMaxTokens: document.getElementById("settingMaxTokens"),
    settingMaxTokensVal: document.getElementById("settingMaxTokensVal"),
    settingApproval: document.getElementById("settingApproval"),
    settingStrictSk: document.getElementById("settingStrictSk"),
    resetSettingsBtn: document.getElementById("resetSettingsBtn"),
    saveSettingsBtn: document.getElementById("saveSettingsBtn"),
    trainModal: document.getElementById("trainModal"),
    closeTrainModal: document.getElementById("closeTrainModal"),
    statVer: document.getElementById("statVer"),
    statStep: document.getElementById("statStep"),
    statLoss: document.getElementById("statLoss"),
    statFbCount: document.getElementById("statFbCount"),
    quizBtn: document.getElementById("quizBtn"),
    testPromptBtn: document.getElementById("testPromptBtn"),
    copyPromptBtn: document.getElementById("copyPromptBtn"),
    teachQuestion: document.getElementById("teachQuestion"),
    teachAnswer: document.getElementById("teachAnswer"),
    aiPreviewBox: document.getElementById("aiPreviewBox"),
    aiPreviewText: document.getElementById("aiPreviewText"),
    saveTeachBtn: document.getElementById("saveTeachBtn"),
    trainStatusMsg: document.getElementById("trainStatusMsg"),
    themeToggle: document.getElementById("themeToggle"),
    clearBtn: document.getElementById("clearBtn"),
    emptyState: document.getElementById("emptyState"),
    examples: document.getElementById("examples"),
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
    if (!q) return "search";
    const qa = normAscii(q).replace(/[?!.]+$/, "");
    if (chatHistory.length > 0 && /^(viac|dalsie|dalsi|este|ine|iny|ina|ukaz viac|ukaz dalsie|daj viac|daj dalsie|pokracuj)\b/.test(qa)) {
      return lastToolUsed || "search";
    }
    if (/(kto si|ako sa volas|co si zac|co vies robit|co dokazes|kto ta vytvoril|akym jazykom|si slovak ai)/.test(qa)) return "identity";
    if (/https?:\/\/\S+/i.test(q)) return "fetch_url";
    if (/(gif|obrazok|obrazky|fotk|ukaz mi |posli mi )/.test(qa)) return "media";
    if (/(spravy|novinky|aktuality|co sa stalo dnes)/.test(qa)) return "news";
    if (/(pocasie|predpoved|teplota|stupnov|prsat|snezit|vietor)/.test(qa)) return "weather";
    if (
      /^(vypocitaj|kolko je|spocitaj)\b/.test(qa) ||
      /^[\s\d+\-*/^().,%]+$/.test(qa.replace(/x/g, "*")) ||
      /\d+\s*(%|km|m|cm|mm|kg|g|c|f|l|gal)\s+(z|na|do|v)\b/.test(qa) ||
      /\b(eur|usd|czk|gbp|pln|chf|huf)\b.*\b(na|do|v|to)\b.*\b(eur|usd|czk|gbp|pln|chf|huf)\b/.test(qa)
    ) {
      return "calc";
    }
    if (/(oprav|pravopis|diakritik|ypsilon|i\/y|gramatik|skontroluj)/.test(qa)) return "proofread";
    if (/(diktat|doplnovac|vybrane slova)/.test(qa)) return "diktat";
    if (q.length >= 24 && !/[áäčďéíĺľňóôŕšťúýž]/i.test(q) && /\b(sme|som|vcera|slovensko|ktory|velmi|moze|krasni|jazik)\b/.test(qa)) {
      return "proofread";
    }
    if (/(zhrn|sumariz|skrat|hlavne body)/.test(qa) || (q.length >= 380 && !q.endsWith("?"))) return "summarize";
    if (/^(ahoj|cau|nazdar|dobry den|dakujem|ako sa mas|nic|pohoda|ok|neviem|haha|hehe)\b/.test(qa)) return "chat";
    if (/(hlbkovy vyskum|sprav vyskum|vyskum o|research|analyzuj podrobne)/.test(qa)) return "research";
    if (/(vytvor web|vytvor stranku|vytvor app|dev container|vytvor preview|na \/web\/|na \/app\/|na \/demo\/)/.test(qa)) return "dev_container";
    if (/(agenticky|krok po kroku|naplanuj mi|urob plan|zisti aj|a zaroven)/.test(qa)) return "agent";
    if (/(kto je |kto bol |co je |co znamena|vysvetli|ako funguje|preco |kedy vznik|hlavne mesto|najvyssi|aka je |aky je |ake je |kolko dni|farby |wikipedia)/.test(qa)) return "wiki";
    return "search";
  }

  function updateRouteBadge() {
    const meta = MODEL_META[selectedModel] || MODEL_META.flash;
    if (!meta.auto) {
      els.routeBadge.textContent = meta.badge || meta.name;
      return;
    }
    const predicted = predictAutoTool(els.promptInput.value);
    els.routeBadge.textContent = `${meta.name} → ${TOOL_LABELS[predicted] || "Web"}`;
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

  function renderTrainingStatus(tr) {
    if (!tr) return;
    if (tr.version) {
      els.versionPill.textContent = `v${tr.version}`;
      els.statVer.textContent = `v${tr.version}`;
    }
    const stageNames = {
      prepare_data: "Príprava dát",
      pretrain: "Predtréning 70M",
      sft: "SFT doladenie",
      done: "Tréning dokončený"
    };
    const stName = stageNames[tr.stage] || tr.stage || "Tréning";
    const pct = Number(tr.percent || 0);
    const step = Number(tr.step || 0);
    const maxSteps = Number(tr.max_steps || 8000);
    const lossStr = tr.loss != null ? ` · loss ${Number(tr.loss).toFixed(2)}` : "";
    const valStr = tr.val_loss != null ? ` · val ${Number(tr.val_loss).toFixed(2)}` : "";
    const tokStr = tr.tok_s != null ? ` · ${Math.round(tr.tok_s / 1000)}k tok/s` : "";

    els.trainingLabel.textContent = `${stName} (${tr.gpu || "GPU"}): krok ${step}/${maxSteps}${lossStr}${valStr}${tokStr}`;
    els.trainingPct.textContent = `${pct.toFixed(1)}%`;
    els.trainingBarFill.style.width = `${Math.min(100, Math.max(0, pct))}%`;

    els.statStep.textContent = `${step}/${maxSteps}`;
    els.statLoss.textContent = `${tr.loss != null ? Number(tr.loss).toFixed(2) : "—"} / ${tr.val_loss != null ? Number(tr.val_loss).toFixed(2) : "—"}`;
    els.statFbCount.textContent = String(tr.web_feedback_count ?? 0);
  }

  async function refreshTrainingStatus() {
    try {
      const res = await fetch("/v1/training", { cache: "no-store" });
      if (res.ok) renderTrainingStatus(await res.json());
    } catch {}
  }

  async function checkHealth() {
    try {
      const res = await fetch("/v1/health", { cache: "no-store" });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      els.healthDot.classList.toggle("is-online", Boolean(data.llama_ready));
      els.healthDot.classList.toggle("is-offline", !data.llama_ready);
      els.healthLabel.textContent = data.llama_ready ? "70M · Online" : "Pripravený";
      if (data.training) renderTrainingStatus(data.training);
    } catch {
      els.healthDot.classList.remove("is-online");
      els.healthDot.classList.add("is-offline");
      els.healthLabel.textContent = "Offline";
    }
  }

  function escHtml(s) {
    return s
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function safeUrl(u) {
    return /^https?:\/\//i.test(u) ? u : "";
  }

  function formatInline(escaped, sourcesById) {
    // Preserve inline `code` spans first
    const codeTokens = [];
    let txt = escaped.replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = codeTokens.length;
      codeTokens.push(`<code>${code}</code>`);
      return `@@CODE_${idx}@@`;
    });

    // Markdown images ![alt](https://...)
    txt = txt.replace(/!\[([^\]]*)\]\((https?:\/\/[^\s)]+)\)/g, (_, alt, url) => {
      const clean = safeUrl(url);
      if (!clean) return alt;
      return `</p><figure class="media-card"><a href="${clean}" target="_blank" rel="noopener noreferrer"><img src="${clean}" alt="${alt}" loading="lazy" referrerpolicy="no-referrer" onerror="this.closest('figure').remove()" /></a>${alt ? `<figcaption>${alt}</figcaption>` : ""}</figure><p>`;
    });

    // Markdown links [text](https://...)
    txt = txt.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
      const clean = safeUrl(url);
      return clean ? `<a class="md-link" href="${clean}" target="_blank" rel="noopener noreferrer">${label}</a>` : label;
    });

    // Bold, italic, strikethrough
    txt = txt.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    txt = txt.replace(/__([^_]+)__/g, "<strong>$1</strong>");
    txt = txt.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    txt = txt.replace(/~~([^~]+)~~/g, "<del>$1</del>");

    // Clickable [1] citations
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
    const fencedRe = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
    let last = 0;
    let match;
    while ((match = fencedRe.exec(rawText)) !== null) {
      if (match.index > last) blocks.push({ type: "md", text: rawText.slice(last, match.index) });
      blocks.push({ type: "code", lang: match[1], text: match[2] });
      last = fencedRe.lastIndex;
    }
    if (last < rawText.length) blocks.push({ type: "md", text: rawText.slice(last) });

    let htmlOut = "";
    for (const blk of blocks) {
      if (blk.type === "code") {
        htmlOut += `<pre><code>${escHtml(blk.text)}</code></pre>`;
        continue;
      }

      const lines = blk.text.split(/\r?\n/);
      let inList = false;
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) {
          if (inList) { htmlOut += "</ul>"; inList = false; }
          continue;
        }
        const hMatch = /^(#{1,3})\s+(.+)$/.exec(line);
        if (hMatch) {
          if (inList) { htmlOut += "</ul>"; inList = false; }
          const lvl = hMatch[1].length;
          htmlOut += `<h${lvl}>${formatInline(escHtml(hMatch[2]), sourcesById)}</h${lvl}>`;
          continue;
        }
        const qMatch = /^>\s+(.+)$/.exec(line);
        if (qMatch) {
          if (inList) { htmlOut += "</ul>"; inList = false; }
          htmlOut += `<blockquote>${formatInline(escHtml(qMatch[1]), sourcesById)}</blockquote>`;
          continue;
        }
        const liMatch = /^[-*•]\s+(.+)$/.exec(line);
        if (liMatch) {
          if (!inList) { htmlOut += "<ul>"; inList = true; }
          htmlOut += `<li>${formatInline(escHtml(liMatch[1]), sourcesById)}</li>`;
          continue;
        }
        if (inList) { htmlOut += "</ul>"; inList = false; }
        htmlOut += `<p>${formatInline(escHtml(line), sourcesById)}</p>`;
      }
      if (inList) htmlOut += "</ul>";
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
          btn.textContent = "Skopírované ✓";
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
    turn.className = "turn";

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
    spinner.className = "spinner-ring";
    const toolBadge = document.createElement("span");
    toolBadge.className = "tool-badge";
    toolBadge.textContent = TOOL_LABELS[initialTool] || "Auto";
    const statusLabel = document.createElement("span");
    statusLabel.className = "status-label";
    statusLabel.textContent = "Premýšľam...";
    const timerSpan = document.createElement("span");
    timerSpan.className = "metrics-text";
    timerSpan.textContent = "0.0s";
    const chevron = document.createElement("span");
    chevron.className = "thought-chevron";
    chevron.textContent = "▾";

    thoughtToggle.append(spinner, toolBadge, statusLabel, timerSpan, chevron);

    const thoughtPanel = document.createElement("div");
    thoughtPanel.className = "thought-panel";

    thoughtToggle.addEventListener("click", () => {
      const opening = !thoughtPanel.classList.contains("is-open");
      thoughtPanel.classList.toggle("is-open", opening);
      thoughtToggle.setAttribute("aria-expanded", opening ? "true" : "false");
    });

    thoughtWrap.append(thoughtToggle, thoughtPanel);

    const progressTrack = document.createElement("div");
    progressTrack.className = "progress-track";
    const progressFill = document.createElement("div");
    progressFill.className = "progress-fill";
    progressTrack.appendChild(progressFill);

    const sourcesRow = document.createElement("div");
    sourcesRow.className = "sources-row";
    sourcesRow.hidden = true;

    const body = document.createElement("div");
    body.className = "msg-body is-streaming";
    body.hidden = true;

    const actions = document.createElement("div");
    actions.className = "turn-actions";
    actions.hidden = true;
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "copy-btn";
    copyBtn.textContent = "Kopírovať";
    const goodBtn = document.createElement("button");
    goodBtn.type = "button";
    goodBtn.className = "copy-btn";
    goodBtn.textContent = "Dobrá";
    const teachBtn = document.createElement("button");
    teachBtn.type = "button";
    teachBtn.className = "copy-btn";
    teachBtn.textContent = "Opraviť a naučiť";
    actions.append(copyBtn, goodBtn, teachBtn);

    col.append(thoughtWrap, progressTrack, sourcesRow, body, actions);
    aRow.append(spark, col);
    turn.append(userRow, aRow);
    els.thread.appendChild(turn);
    els.workspace.scrollTop = els.workspace.scrollHeight;

    return {
      spark,
      spinner,
      toolBadge,
      statusLabel,
      timerSpan,
      thoughtToggle,
      thoughtPanel,
      progressTrack,
      sourcesRow,
      body,
      actions,
      copyBtn,
      goodBtn,
      teachBtn,
      stepCount: 0
    };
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

  async function submitPrompt(rawQuery, isApproved = false) {
    const query = rawQuery.trim();
    if (!query || activeAbort) return;

    const selectedMode = selectedModel;
    const predictedTool = MODEL_META[selectedModel]?.auto ? predictAutoTool(query) : selectedModel;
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
      const sec = ((performance.now() - startedAt) / 1000).toFixed(1);
      ui.timerSpan.textContent = `${sec}s`;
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
        ui.copyBtn.textContent = "Skopírované ✓";
        setTimeout(() => { ui.copyBtn.textContent = "Kopírovať"; }, 1600);
      } catch {}
    });

    ui.goodBtn.addEventListener("click", async () => {
      if (!accumulated) return;
      ui.goodBtn.disabled = true;
      try {
        const fb = await fetch("/v1/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query, assistant: accumulated, rating: "good", tool: resolvedTool })
        });
        if (fb.ok) {
          const d = await fb.json();
          ui.goodBtn.textContent = `Uložené ✓ (${d.web_feedback_count})`;
          refreshTrainingStatus();
        }
      } catch {
        ui.goodBtn.disabled = false;
      }
    });

    ui.teachBtn.addEventListener("click", () => {
      openTrainModal(query, accumulated);
    });

    try {
      const historySlice = chatHistory.slice(-8).map((h) => ({
        role: h.role,
        content: h.content.slice(0, 1200),
        tool: h.tool || null
      }));
      const res = await fetch("/v1/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          mode: selectedMode,
          history: historySlice,
          max_tokens: Number(aiSettings.maxTokens || 440),
          temperature: predictedTool === "proofread" ? 0.15 : Number(aiSettings.temperature ?? 0.3),
          enabled_tools: enabledTools ? Array.from(enabledTools) : null,
          require_approval: Boolean(aiSettings.requireApproval),
          approved: Boolean(isApproved),
          strict_slovak: Boolean(aiSettings.strictSlovak)
        }),
        signal: activeAbort.signal
      });

      if (!res.ok) {
        const errText = await res.text();
        throw new Error(errText || `HTTP ${res.status}`);
      }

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
          const payload = JSON.parse(dataLines.join("\n"));

          if (eventType === "status") {
            if (payload.tool) {
              resolvedTool = payload.tool;
              ui.toolBadge.textContent = TOOL_LABELS[payload.tool] || payload.tool;
            }
            if (payload.label) {
              ui.statusLabel.textContent = payload.label;
              els.metricsBadge.textContent = payload.label;
            }
            if (payload.thought) {
              addThoughtStep(ui, payload.thought, startedAt);
            }
          } else if (eventType === "meta") {
            sources = payload.sources || [];
            searchMs = Number(payload.search_ms || 0);
            if (payload.tool) {
              resolvedTool = payload.tool;
              ui.toolBadge.textContent = TOOL_LABELS[payload.tool] || payload.tool;
            }
            renderSources(ui.sourcesRow, sources);
          } else if (eventType === "token") {
            if (ui.body.hidden) {
              ui.progressTrack.hidden = true;
              ui.body.hidden = false;
            }
            accumulated += payload.text || "";
            lastTokS = Number(payload.tok_s || 0);
            totalTokens = Number(payload.tokens || 0);
            renderMarkdown(ui.body, accumulated, sources);
            const metric = `${lastTokS.toFixed(1)} tok/s` + (searchMs > 0 ? ` · ${searchMs} ms` : "");
            els.metricsBadge.textContent = metric;
            els.workspace.scrollTop = els.workspace.scrollHeight;
          } else if (eventType === "done") {
            if (payload.tool) resolvedTool = payload.tool;
            lastToolUsed = resolvedTool;
            if (accumulated.trim()) {
              chatHistory.push({ role: "user", content: query, tool: resolvedTool });
              chatHistory.push({ role: "assistant", content: accumulated, tool: resolvedTool });
              if (chatHistory.length > 12) chatHistory = chatHistory.slice(-12);
            }
            lastTokS = Number(payload.tok_s || lastTokS);
            totalTokens = Number(payload.tokens || totalTokens);
            const totalSec = ((performance.now() - startedAt) / 1000).toFixed(1);
            const summary = `${totalTokens} tok` + (searchMs > 0 ? ` · ${searchMs} ms` : "");
            ui.statusLabel.textContent = `Postup myslenia (${ui.stepCount} krokov · ${totalSec}s)`;
            ui.timerSpan.textContent = summary;
            els.metricsBadge.textContent = `${lastTokS.toFixed(1)} tok/s`;
            ui.actions.hidden = false;
          } else if (eventType === "approval_required") {
            ui.progressTrack.hidden = true;
            ui.body.hidden = false;
            ui.statusLabel.textContent = "Čaká na schválenie nástrojov";
            const box = document.createElement("div");
            box.className = "approval-card";
            const desc = document.createElement("p");
            desc.textContent = payload.summary || "Nástroj vyžaduje vaše schválenie pred spustením.";
            const list = document.createElement("div");
            list.className = "approval-tools-list";
            list.textContent = "Plánované nástroje: " + (payload.tools || [payload.tool]).join(", ");
            const row = document.createElement("div");
            row.className = "approval-actions";
            const okBtn = document.createElement("button");
            okBtn.type = "button";
            okBtn.className = "pill-btn primary-pill";
            okBtn.textContent = "Schváliť a spustiť";
            const noBtn = document.createElement("button");
            noBtn.type = "button";
            noBtn.className = "pill-btn";
            noBtn.textContent = "Zamietnuť";
            okBtn.addEventListener("click", () => {
              okBtn.disabled = true;
              noBtn.disabled = true;
              box.innerHTML = "<span class='approval-done'>Schválené — spúšťam...</span>";
              setTimeout(() => submitPrompt(query, true), 50);
            });
            noBtn.addEventListener("click", () => {
              okBtn.disabled = true;
              noBtn.disabled = true;
              box.innerHTML = "<span class='approval-done'>Spustenie nástroja zamietnuté používateľom.</span>";
            });
            row.append(okBtn, noBtn);
            box.append(desc, list, row);
            ui.body.appendChild(box);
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

  els.themeToggle.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
  });

  els.clearBtn.addEventListener("click", () => {
    if (activeAbort) activeAbort.abort();
    chatHistory = [];
    lastToolUsed = null;
    els.thread.innerHTML = "";
    els.thread.hidden = true;
    els.emptyState.hidden = false;
    els.metricsBadge.textContent = "pripravený";
    updateRouteBadge();
  });

  els.stopBtn.addEventListener("click", () => {
    if (activeAbort) activeAbort.abort();
  });

  els.promptInput.addEventListener("input", () => {
    autoResize();
    updateRouteBadge();
  });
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
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitPrompt(els.promptInput.value);
    }
  });

  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitPrompt(els.promptInput.value);
  });

  function openTrainModal(prefillQ = "", prefillA = "") {
    els.teachQuestion.value = prefillQ;
    els.teachAnswer.value = prefillA;
    els.aiPreviewBox.hidden = true;
    els.trainStatusMsg.textContent = "";
    els.trainModal.hidden = false;
    refreshTrainingStatus();
  }

  els.trainBtn.addEventListener("click", () => openTrainModal());
  els.trainingStrip.addEventListener("click", () => openTrainModal());
  els.closeTrainModal.addEventListener("click", () => {
    els.trainModal.hidden = true;
  });
  let modalBackdropPointerDown = false;
  els.trainModal.addEventListener("pointerdown", (e) => {
    modalBackdropPointerDown = e.target === els.trainModal;
  });
  els.trainModal.addEventListener("click", (e) => {
    if (modalBackdropPointerDown && e.target === els.trainModal) {
      els.trainModal.hidden = true;
    }
    modalBackdropPointerDown = false;
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !els.trainModal.hidden) {
      els.trainModal.hidden = true;
    }
  });

  if (els.copyPromptBtn) {
    els.copyPromptBtn.addEventListener("click", async () => {
      const q = els.teachQuestion.value.trim();
      if (!q) {
        els.trainStatusMsg.textContent = "Najprv zadaj alebo načítaj otázku.";
        return;
      }
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(q);
        } else {
          els.teachQuestion.select();
          document.execCommand("copy");
        }
        els.trainStatusMsg.textContent = "Zadanie skopírované do schránky ✓";
      } catch {
        els.teachQuestion.select();
        els.trainStatusMsg.textContent = "Text označený — stlač Ctrl+C.";
      }
    });
  }

  els.quizBtn.addEventListener("click", async () => {
    els.trainStatusMsg.textContent = "Načítavam výzvu...";
    try {
      const r = await fetch("/v1/feedback/quiz");
      if (r.ok) {
        const q = await r.json();
        els.teachQuestion.value = q.prompt || "";
        els.teachAnswer.value = "";
        els.aiPreviewBox.hidden = true;
        els.trainStatusMsg.textContent = q.hint ? `Tip: ${q.hint}` : "";
      }
    } catch {
      els.trainStatusMsg.textContent = "Nepodarilo sa načítať výzvu.";
    }
  });

  els.testPromptBtn.addEventListener("click", async () => {
    const q = els.teachQuestion.value.trim();
    if (!q) return;
    els.aiPreviewBox.hidden = false;
    els.aiPreviewText.textContent = "Testujem aktuálnu odpoveď...";
    try {
      const res = await fetch("/v1/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, mode: "auto", max_tokens: 220 })
      });
      const raw = await res.text();
      let txt = "";
      for (const frame of raw.split(/\r?\n\r?\n/)) {
        if (frame.includes("event: token")) {
          const m = /data:\s*(\{.*\})/.exec(frame);
          if (m) txt += JSON.parse(m[1]).text || "";
        }
      }
      els.aiPreviewText.textContent = txt.trim() || "(prázdna odpoveď)";
      if (!els.teachAnswer.value.trim() && txt.trim()) {
        els.teachAnswer.value = txt.trim();
      }
    } catch {
      els.aiPreviewText.textContent = "Chyba pri testovaní.";
    }
  });

  els.saveTeachBtn.addEventListener("click", async () => {
    const q = els.teachQuestion.value.trim();
    const a = els.teachAnswer.value.trim();
    if (!q || !a) {
      els.trainStatusMsg.textContent = "Vyplň otázku aj správnu slovenskú odpoveď.";
      return;
    }
    els.saveTeachBtn.disabled = true;
    els.trainStatusMsg.textContent = "Ukladám...";
    try {
      const res = await fetch("/v1/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, assistant: a, rating: "teach", tool: "web_studio" })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Chyba uloženia");
      els.trainStatusMsg.textContent = `Uložené! Celkom z webu: ${data.web_feedback_count} príkladov.`;
      refreshTrainingStatus();
    } catch (err) {
      els.trainStatusMsg.textContent = `Chyba: ${err.message}`;
    } finally {
      els.saveTeachBtn.disabled = false;
    }
  });

  function bindBackdropClose(modalEl) {
    if (!modalEl) return;
    let down = false;
    modalEl.addEventListener("pointerdown", (e) => { down = e.target === modalEl; });
    modalEl.addEventListener("click", (e) => {
      if (down && e.target === modalEl) modalEl.hidden = true;
      down = false;
    });
  }
  bindBackdropClose(els.trainModal);
  bindBackdropClose(els.toolsModal);
  bindBackdropClose(els.settingsModal);

  async function refreshPreviewsList() {
    if (!els.previewsList) return;
    try {
      const r = await fetch("/v1/previews");
      if (!r.ok) return;
      const d = await r.json();
      const items = d.items || [];
      if (!items.length) {
        els.previewsList.textContent = "Zatiaľ nie sú vytvorené žiadne dev náhľady. Požiadajte AI napr. o vytvorenie kalkulačky na /web/kalkulacka/.";
        return;
      }
      els.previewsList.innerHTML = "";
      for (const item of items) {
        const row = document.createElement("div");
        row.className = "preview-row";
        const link = document.createElement("a");
        link.href = item.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = `${item.url} (${item.size_bytes} B)`;
        const del = document.createElement("button");
        del.type = "button";
        del.className = "pill-btn";
        del.textContent = "Vymazať";
        del.addEventListener("click", async () => {
          await fetch(`/v1/previews/${item.kind}/${item.name}`, { method: "DELETE" });
          refreshPreviewsList();
        });
        row.append(link, del);
        els.previewsList.appendChild(row);
      }
    } catch {
      els.previewsList.textContent = "Nepodarilo sa načítať náhľady.";
    }
  }

  async function openToolsModal() {
    if (!els.toolsModal) return;
    els.toolsModal.hidden = false;
    if (els.requireApprovalChk) els.requireApprovalChk.checked = Boolean(aiSettings.requireApproval);
    refreshPreviewsList();
    if (!allToolsCatalog.length) {
      try {
        const r = await fetch("/v1/tools");
        if (r.ok) {
          const d = await r.json();
          allToolsCatalog = d.tools || [];
          if (!enabledTools) enabledTools = new Set(allToolsCatalog.map((t) => t.id));
        }
      } catch {}
    }
    if (els.toolsGrid) {
      els.toolsGrid.innerHTML = "";
      for (const t of allToolsCatalog) {
        const card = document.createElement("label");
        card.className = "tool-item";
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = !enabledTools || enabledTools.has(t.id);
        chk.addEventListener("change", () => {
          if (!enabledTools) enabledTools = new Set(allToolsCatalog.map((x) => x.id));
          if (chk.checked) enabledTools.add(t.id);
          else enabledTools.delete(t.id);
          localStorage.setItem("slovak_ai_enabled_tools", JSON.stringify(Array.from(enabledTools)));
        });
        const info = document.createElement("div");
        info.className = "tool-item-info";
        info.innerHTML = `<strong>${escHtml(t.name)}</strong><span>${escHtml(t.desc)}</span>`;
        card.append(chk, info);
        els.toolsGrid.appendChild(card);
      }
    }
  }

  if (els.toolsBtn) els.toolsBtn.addEventListener("click", openToolsModal);
  if (els.closeToolsModal) els.closeToolsModal.addEventListener("click", () => { els.toolsModal.hidden = true; });
  if (els.refreshPreviewsBtn) els.refreshPreviewsBtn.addEventListener("click", refreshPreviewsList);
  if (els.requireApprovalChk) {
    els.requireApprovalChk.addEventListener("change", () => {
      aiSettings.requireApproval = els.requireApprovalChk.checked;
      localStorage.setItem("slovak_ai_settings", JSON.stringify(aiSettings));
    });
  }
  if (els.enableAllToolsBtn) {
    els.enableAllToolsBtn.addEventListener("click", () => {
      enabledTools = new Set(allToolsCatalog.map((t) => t.id));
      localStorage.setItem("slovak_ai_enabled_tools", JSON.stringify(Array.from(enabledTools)));
      openToolsModal();
    });
  }

  function openSettingsModal() {
    if (!els.settingsModal) return;
    els.settingTemp.value = String(aiSettings.temperature);
    els.settingTempVal.textContent = Number(aiSettings.temperature).toFixed(2);
    els.settingMaxTokens.value = String(aiSettings.maxTokens);
    els.settingMaxTokensVal.textContent = String(aiSettings.maxTokens);
    els.settingApproval.checked = Boolean(aiSettings.requireApproval);
    els.settingStrictSk.checked = Boolean(aiSettings.strictSlovak);
    els.settingsModal.hidden = false;
  }
  if (els.settingsBtn) els.settingsBtn.addEventListener("click", openSettingsModal);
  if (els.closeSettingsModal) els.closeSettingsModal.addEventListener("click", () => { els.settingsModal.hidden = true; });
  if (els.settingTemp) els.settingTemp.addEventListener("input", () => { els.settingTempVal.textContent = Number(els.settingTemp.value).toFixed(2); });
  if (els.settingMaxTokens) els.settingMaxTokens.addEventListener("input", () => { els.settingMaxTokensVal.textContent = els.settingMaxTokens.value; });
  if (els.saveSettingsBtn) {
    els.saveSettingsBtn.addEventListener("click", () => {
      aiSettings = {
        temperature: Number(els.settingTemp.value),
        maxTokens: Number(els.settingMaxTokens.value),
        requireApproval: els.settingApproval.checked,
        strictSlovak: els.settingStrictSk.checked
      };
      localStorage.setItem("slovak_ai_settings", JSON.stringify(aiSettings));
      els.settingsModal.hidden = true;
    });
  }
  if (els.resetSettingsBtn) {
    els.resetSettingsBtn.addEventListener("click", () => {
      aiSettings = { ...DEFAULT_SETTINGS };
      localStorage.setItem("slovak_ai_settings", JSON.stringify(aiSettings));
      openSettingsModal();
    });
  }

  initTheme();
  updateRouteBadge();
  checkHealth();
  setInterval(refreshTrainingStatus, 30000);
})();
