/* =========================================================
   DishBot Frontend — Zero-Dependency SPA Client
   Uses strictly the 3 backend endpoints:
     GET  /health
     POST /chat         { message, user_id }
     POST /rag/retrieve { query, knowledge_base? }
   ========================================================= */

(() => {
  "use strict";

  // Same-origin when served by FastAPI; fallback if opened via file://
  const API_BASE = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";
  const STORAGE_KEY_MESSAGES = "dishbot_ui_messages_v1";
  const STORAGE_KEY_THEME = "dishbot_ui_theme_v1";
  const STORAGE_KEY_USER = "dishbot_ui_user_v1";

  const VIEW_META = {
    chat: {
      title: "Support Chat",
      subtitle: "Agentic DishTV support · Supervisor–Worker Workflow",
    },
    rag: {
      title: "Knowledge Search",
      subtitle: "Local vector retrieval over DishTV & TechChefz indexes ($0 LLM cost)",
    },
    health: {
      title: "System Status",
      subtitle: "MongoDB, vector indexes, Anthropic config, and Phoenix tracing",
    },
  };

  const BOT_SVG = `<svg viewBox="0 0 32 32" fill="none" aria-hidden="true">
    <path d="M9.5 19.5a6.5 6.5 0 0 1 9.2-9.2l-9.2 9.2Z" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/>
    <path d="M14.2 14.8l3.3 3.3" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
    <path d="M18.5 9.5a6.5 6.5 0 0 1 4 4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" opacity="0.9"/>
    <path d="M12.5 23.5h7M16 20v3.5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
  </svg>`;

  const LINK_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><path d="M15 3h6v6"/><path d="M10 14 21 3"/></svg>`;
  const DOC_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M16 13H8M16 17H8M10 9H8"/></svg>`;

  // Application state
  const state = {
    view: "chat",
    userId: localStorage.getItem(STORAGE_KEY_USER) || "user_001",
    messagesByUser: loadMessages(),
    sending: false,
    ragKb: "",
    ragLoading: false,
    health: null,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);
  const el = {
    sidebar: $("sidebar"),
    backdrop: $("sidebar-backdrop"),
    sidebarOpen: $("sidebar-open"),
    sidebarClose: $("sidebar-close"),
    navItems: document.querySelectorAll(".nav-item"),
    views: {
      chat: $("view-chat"),
      rag: $("view-rag"),
      health: $("view-health"),
    },
    viewTitle: $("view-title"),
    viewSubtitle: $("view-subtitle"),
    userIdInput: $("user-id-input"),
    presetChips: document.querySelectorAll(".preset-chip"),
    headerUserPill: $("header-user-pill"),
    headerUserId: $("header-user-id"),
    clearViewBtn: $("clear-view-btn"),
    themeToggle: $("theme-toggle"),
    // Status
    sidebarStatusDot: $("sidebar-status-dot"),
    sidebarStatusLabel: $("sidebar-status-label"),
    sidebarStatusSub: $("sidebar-status-sub"),
    headerStatusPill: $("header-status-pill"),
    headerStatusText: $("header-status-text"),
    docsLink: $("docs-link"),
    phoenixLink: $("phoenix-link"),
    // Chat
    chatScroll: $("chat-scroll"),
    chatEmpty: $("chat-empty"),
    messageList: $("message-list"),
    chatForm: $("chat-form"),
    chatInput: $("chat-input"),
    charCount: $("char-count"),
    sendBtn: $("send-btn"),
    // RAG
    ragForm: $("rag-form"),
    ragInput: $("rag-input"),
    ragSubmit: $("rag-submit"),
    ragSegBtns: document.querySelectorAll(".seg-btn"),
    ragStatus: $("rag-status"),
    ragResults: $("rag-results"),
    ragEmpty: $("rag-empty"),
    // Health
    healthBanner: $("health-banner"),
    healthBannerDot: $("health-banner-dot"),
    healthBannerTitle: $("health-banner-title"),
    healthBannerSub: $("health-banner-sub"),
    refreshHealthBtn: $("refresh-health-btn"),
    healthRaw: $("health-raw"),
    toast: $("toast"),
  };

  // ---------- Safe utilities ----------
  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeHttpUrl(value) {
    try {
      const url = new URL(String(value).trim());
      return url.protocol === "https:" || url.protocol === "http:" ? url.href : null;
    } catch {
      return null;
    }
  }

  function loadMessages() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY_MESSAGES);
      const parsed = raw ? JSON.parse(raw) : {};
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch {
      return {};
    }
  }

  function saveMessages() {
    try {
      localStorage.setItem(STORAGE_KEY_MESSAGES, JSON.stringify(state.messagesByUser));
    } catch {
      // ignore quota errors
    }
  }

  let toastTimer = null;
  function showToast(message) {
    el.toast.textContent = message;
    el.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.toast.hidden = true;
    }, 2200);
  }

  function formatTime(iso) {
    try {
      return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    } catch {
      return "";
    }
  }

  function formatInlineTokens(escapedLine) {
    return escapedLine
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(#?TKT-[A-Z0-9]+)/g, '<span class="inline-badge">$1</span>')
      .replace(/((?:MOCK|DUMMY-TXN)-[A-Za-z0-9]+)/g, '<span class="inline-badge">$1</span>');
  }

  function formatAssistantText(rawText) {
    const text = String(rawText || "");
    const lines = text.split(/\r?\n/);
    const blocks = [];
    let listItems = [];

    const flushList = () => {
      if (listItems.length) {
        blocks.push(`<ol class="msg-list">${listItems.join("")}</ol>`);
        listItems = [];
      }
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        flushList();
        continue;
      }

      if (/^Note:\s+this may include prices/i.test(line)) {
        flushList();
        blocks.push(`<div class="verify-note">${escapeHtml(line)}</div>`);
        continue;
      }

      if (/^\(Demo[: ]/i.test(line) || /^\(Your pending recharge was cancelled/i.test(line)) {
        flushList();
        blocks.push(`<div class="demo-note">${escapeHtml(line)}</div>`);
        continue;
      }

      const numbered = line.match(/^\d+\.\s+(.*)$/);
      if (numbered) {
        listItems.push(`<li>${formatInlineTokens(escapeHtml(numbered[1]))}</li>`);
        continue;
      }

      flushList();
      blocks.push(`<p>${formatInlineTokens(escapeHtml(line))}</p>`);
    }

    flushList();
    return blocks.join("") || `<p>${escapeHtml(text)}</p>`;
  }

  function renderSourceChips(sourceStr) {
    if (!sourceStr) return "";
    const parts = String(sourceStr)
      .split(/;\s+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (!parts.length) return "";

    const chips = parts
      .map((part) => {
        const href = safeHttpUrl(part);
        if (href) {
          let label = part;
          try {
            const u = new URL(href);
            label = u.hostname.replace(/^www\./, "") + (u.pathname !== "/" ? u.pathname : "");
          } catch {
            // keep raw
          }
          return `<a class="source-chip" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer" title="${escapeHtml(href)}">
            ${LINK_SVG}<span>${escapeHtml(label)}</span>
          </a>`;
        }
        return `<span class="source-chip" title="${escapeHtml(part)}">
          ${DOC_SVG}<span>${escapeHtml(part)}</span>
        </span>`;
      })
      .join("");

    return `<div class="source-row"><span class="source-label">Sources</span>${chips}</div>`;
  }

  function isApprovalPrompt(text) {
    return /do you approve\?\s*\(yes\/no\)/i.test(String(text || ""));
  }

  function userInitials(userId) {
    const clean = (userId || "U").trim();
    return clean.slice(0, 2).toUpperCase();
  }

  // ---------- Theme ----------
  function initTheme() {
    const saved = localStorage.getItem(STORAGE_KEY_THEME);
    if (saved === "dark" || saved === "light") {
      document.documentElement.setAttribute("data-theme", saved);
    } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      document.documentElement.setAttribute("data-theme", "dark");
    }
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem(STORAGE_KEY_THEME, next);
  }

  // ---------- Navigation ----------
  function setView(viewName) {
    if (!VIEW_META[viewName]) return;
    state.view = viewName;

    el.navItems.forEach((btn) => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });

    Object.entries(el.views).forEach(([key, section]) => {
      section.hidden = key !== viewName;
      section.classList.toggle("active", key === viewName);
    });

    el.viewTitle.textContent = VIEW_META[viewName].title;
    el.viewSubtitle.textContent = VIEW_META[viewName].subtitle;
    el.headerUserPill.hidden = viewName !== "chat";

    closeSidebar();

    if (viewName === "health") {
      fetchHealth();
    } else if (viewName === "chat") {
      scrollChatBottom();
      el.chatInput.focus();
    } else if (viewName === "rag") {
      el.ragInput.focus();
    }
  }

  function openSidebar() {
    el.sidebar.classList.add("open");
    el.backdrop.classList.add("open");
  }

  function closeSidebar() {
    el.sidebar.classList.remove("open");
    el.backdrop.classList.remove("open");
  }

  // ---------- User ID session ----------
  function setUserId(raw) {
    const cleaned = String(raw || "").trim().slice(0, 100);
    if (!cleaned) return;
    state.userId = cleaned;
    localStorage.setItem(STORAGE_KEY_USER, cleaned);
    el.userIdInput.value = cleaned;
    el.headerUserId.textContent = cleaned;
    el.presetChips.forEach((chip) => {
      chip.classList.toggle("active", chip.dataset.user === cleaned);
    });
    renderMessages();
  }

  function currentMessages() {
    if (!Array.isArray(state.messagesByUser[state.userId])) {
      state.messagesByUser[state.userId] = [];
    }
    return state.messagesByUser[state.userId];
  }

  // ---------- Chat rendering ----------
  function scrollChatBottom() {
    requestAnimationFrame(() => {
      el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
    });
  }

  function renderMessages() {
    const messages = currentMessages();
    const hasMessages = messages.length > 0 || state.sending;
    el.chatEmpty.hidden = hasMessages;

    const html = messages.map((msg, idx) => {
      const isLast = idx === messages.length - 1;
      const time = formatTime(msg.timestamp);

      if (msg.role === "user") {
        return `<div class="msg-row user">
          <div class="msg-avatar" aria-hidden="true">${escapeHtml(userInitials(state.userId))}</div>
          <div class="msg-content">
            <div class="msg-bubble">${escapeHtml(msg.text)}</div>
            <div class="msg-meta"><span>${escapeHtml(time)}</span></div>
          </div>
        </div>`;
      }

      if (msg.role === "error") {
        return `<div class="msg-row assistant error">
          <div class="msg-avatar" aria-hidden="true">${BOT_SVG}</div>
          <div class="msg-content">
            <div class="msg-bubble">
              <div class="msg-text">
                <p><strong>Request failed${msg.status ? ` (HTTP ${escapeHtml(msg.status)})` : ""}</strong></p>
                <p>${escapeHtml(msg.text)}</p>
              </div>
            </div>
            <div class="msg-meta">
              <span>${escapeHtml(time)}</span>
              ${msg.retryText ? `<button class="meta-btn" type="button" data-retry="${escapeHtml(msg.retryText)}">Retry</button>` : ""}
            </div>
          </div>
        </div>`;
      }

      const showApproval = isLast && !state.sending && isApprovalPrompt(msg.text);
      const approvalHtml = showApproval
        ? `<div class="approval-bar">
            <span class="approval-label">Action required — Confirm mock recharge?</span>
            <button class="btn-approve" type="button" data-quick-reply="Yes">Approve (Yes)</button>
            <button class="btn-cancel" type="button" data-quick-reply="No">Cancel (No)</button>
          </div>`
        : "";

      return `<div class="msg-row assistant">
        <div class="msg-avatar" aria-hidden="true">${BOT_SVG}</div>
        <div class="msg-content">
          <div class="msg-bubble">
            <div class="msg-text">${formatAssistantText(msg.text)}</div>
          </div>
          ${renderSourceChips(msg.source)}
          ${approvalHtml}
          <div class="msg-meta">
            <span>${escapeHtml(time)}</span>
            <button class="meta-btn" type="button" data-copy-idx="${idx}">Copy</button>
          </div>
        </div>
      </div>`;
    });

    if (state.sending) {
      html.push(`<div class="msg-row assistant">
        <div class="msg-avatar" aria-hidden="true">${BOT_SVG}</div>
        <div class="msg-content">
          <div class="msg-bubble">
            <div class="typing-dots" aria-label="DishBot is thinking">
              <span></span><span></span><span></span>
            </div>
          </div>
        </div>
      </div>`);
    }

    el.messageList.innerHTML = html.join("");
    scrollChatBottom();
  }

  function updateComposerState() {
    const len = el.chatInput.value.length;
    el.charCount.textContent = `${len} / 1000`;
    el.sendBtn.disabled = state.sending || !el.chatInput.value.trim();
  }

  function autoResizeTextarea() {
    el.chatInput.style.height = "auto";
    el.chatInput.style.height = Math.min(el.chatInput.scrollHeight, 150) + "px";
  }

  async function sendMessage(rawText) {
    const text = String(rawText ?? el.chatInput.value).trim();
    const userId = el.userIdInput.value.trim() || state.userId;
    if (!text || state.sending) return;

    if (userId !== state.userId) {
      setUserId(userId);
    }

    setView("chat");
    const messages = currentMessages();
    messages.push({
      role: "user",
      text,
      timestamp: new Date().toISOString(),
    });
    saveMessages();

    el.chatInput.value = "";
    autoResizeTextarea();
    state.sending = true;
    updateComposerState();
    renderMessages();

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          user_id: state.userId,
        }),
      });

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        const detail = typeof data.detail === "string"
          ? data.detail
          : Array.isArray(data.detail)
            ? data.detail.map((d) => d.msg).join("; ")
            : `Unexpected error (${res.status}).`;
        messages.push({
          role: "error",
          status: res.status,
          text: detail,
          retryText: text,
          timestamp: new Date().toISOString(),
        });
      } else {
        messages.push({
          role: "assistant",
          text: data.response || "",
          source: data.source || null,
          timestamp: new Date().toISOString(),
        });
      }
    } catch {
      messages.push({
        role: "error",
        status: null,
        text: "Could not reach the DishBot backend. Make sure FastAPI is running on http://127.0.0.1:8000.",
        retryText: text,
        timestamp: new Date().toISOString(),
      });
    } finally {
      state.sending = false;
      saveMessages();
      updateComposerState();
      renderMessages();
      el.chatInput.focus();
      // Refresh cost/status quietly in the background
      fetchHealth(true);
    }
  }

  // ---------- RAG Retrieve ----------
  function setRagKb(kb) {
    state.ragKb = kb;
    el.ragSegBtns.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.kb === kb);
    });
  }

  async function runRagSearch(rawQuery) {
    const query = String(rawQuery ?? el.ragInput.value).trim();
    if (!query || state.ragLoading) return;

    el.ragInput.value = query;
    state.ragLoading = true;
    el.ragSubmit.disabled = true;
    el.ragSubmit.textContent = "Searching…";
    el.ragEmpty.hidden = true;
    el.ragStatus.hidden = false;
    el.ragStatus.className = "rag-status";
    el.ragStatus.textContent = "Searching local vector indexes…";
    el.ragResults.innerHTML = "";

    const payload = { query };
    if (state.ragKb) {
      payload.knowledge_base = state.ragKb;
    }

    const started = performance.now();
    try {
      const res = await fetch(`${API_BASE}/rag/retrieve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({}));
      const ms = Math.round(performance.now() - started);

      if (!res.ok) {
        el.ragStatus.className = "rag-status error";
        el.ragStatus.textContent = data.detail || `Retrieval failed (HTTP ${res.status}).`;
        return;
      }

      const results = Array.isArray(data.results) ? data.results : [];
      const scopeLabel = state.ragKb ? state.ragKb : "both knowledge bases";
      el.ragStatus.textContent = `${results.length} chunk${results.length === 1 ? "" : "s"} retrieved from ${scopeLabel} in ${ms} ms · $0.00 API cost`;

      if (!results.length) {
        el.ragResults.innerHTML = `<div class="panel-card" style="text-align:center;color:var(--text-muted)">
          No matching chunks found for this query.
        </div>`;
        return;
      }

      el.ragResults.innerHTML = results
        .map((chunk, idx) => {
          const score = Number(chunk.score || 0);
          const pct = Math.max(0, Math.min(100, Math.round(score * 100)));
          const kbClass = chunk.knowledge_base === "techchefz" ? "techchefz" : "dishtv";
          const kbName = chunk.knowledge_base === "techchefz" ? "TechChefz" : "DishTV";
          const sourceHref = safeHttpUrl(chunk.source);
          const sourceHtml = sourceHref
            ? `<a class="source-chip" href="${escapeHtml(sourceHref)}" target="_blank" rel="noopener noreferrer">${LINK_SVG}<span>${escapeHtml(chunk.source)}</span></a>`
            : `<span class="source-chip">${DOC_SVG}<span>${escapeHtml(chunk.source)}</span></span>`;

          const meta = chunk.metadata || {};
          const metaEntries = Object.entries(meta)
            .filter(([k]) => k !== "question" && k !== "answer")
            .map(([k, v]) => `<div><div class="meta-kv-key">${escapeHtml(k)}</div><div class="meta-kv-val">${escapeHtml(String(v))}</div></div>`)
            .join("");

          return `<article class="chunk-card">
            <div class="chunk-header">
              <div class="chunk-left">
                <span class="chunk-rank">#${idx + 1}</span>
                <span class="kb-badge ${kbClass}">${kbName}</span>
                <span class="inline-badge">${escapeHtml(chunk.chunk_id)}</span>
              </div>
              <div class="score-wrap" title="Cosine similarity score">
                <div class="score-track"><div class="score-fill" style="width:${pct}%"></div></div>
                <span class="score-value">${score.toFixed(4)}</span>
              </div>
            </div>
            <p class="chunk-text">${escapeHtml(chunk.text)}</p>
            <div class="chunk-footer">
              ${sourceHtml}
              ${meta.requires_live_verification ? '<span class="badge" style="background:var(--warning-soft);color:var(--warning);border:1px solid var(--warning-border)">Verify live</span>' : ""}
            </div>
            ${metaEntries ? `<details class="chunk-meta-details"><summary>Metadata</summary><div class="meta-grid">${metaEntries}</div></details>` : ""}
          </article>`;
        })
        .join("");
    } catch {
      el.ragStatus.className = "rag-status error";
      el.ragStatus.textContent = "Could not reach the DishBot backend. Ensure FastAPI is running on http://127.0.0.1:8000.";
    } finally {
      state.ragLoading = false;
      el.ragSubmit.disabled = false;
      el.ragSubmit.textContent = "Search";
    }
  }

  // ---------- Health ----------
  function setMetric(id, text, tone) {
    const node = $(id);
    if (!node) return;
    node.textContent = text;
    node.className = "metric-value" + (tone ? ` ${tone}` : "");
  }

  function indexTone(status) {
    if (status === "ready") return "ok";
    if (status === "incompatible") return "warn";
    return "bad";
  }

  async function fetchHealth(silent = false) {
    if (!silent) {
      el.refreshHealthBtn.disabled = true;
    }
    try {
      const res = await fetch(`${API_BASE}/health`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const h = await res.json();
      state.health = h;

      const isOk = h.status === "ok";
      const statusClass = isOk ? "ok" : "degraded";
      const statusLabel = isOk ? "Ready" : "Degraded";

      // Sidebar & header pills
      el.sidebarStatusDot.className = `status-dot ${statusClass}`;
      el.sidebarStatusLabel.textContent = `Backend ${statusLabel}`;
      el.sidebarStatusSub.textContent = h.llm_model || "FastAPI connected";

      el.headerStatusPill.className = `status-pill ${statusClass}`;
      el.headerStatusPill.querySelector(".status-dot").className = `status-dot ${statusClass}`;
      el.headerStatusText.textContent = statusLabel;

      // Health view banner
      el.healthBanner.className = `health-banner ${statusClass}`;
      el.healthBannerDot.className = `status-dot ${statusClass}`;
      el.healthBannerTitle.textContent = isOk
        ? "All systems ready"
        : "System degraded — check configuration below";
      el.healthBannerSub.textContent = isOk
        ? "MongoDB, vector indexes, API key, and data approval are ready."
        : "One or more components need attention before live chat works.";

      // Metrics
      setMetric("m-mongo", h.mongodb ? "Connected" : "Unreachable", h.mongodb ? "ok" : "bad");
      const dishtv = h.indexes?.dishtv || "unknown";
      const techchefz = h.indexes?.techchefz || "unknown";
      setMetric("m-idx-dishtv", dishtv, indexTone(dishtv));
      setMetric("m-idx-techchefz", techchefz, indexTone(techchefz));

      setMetric(
        "m-api-key",
        h.anthropic_api_key_configured ? "Configured" : "Missing",
        h.anthropic_api_key_configured ? "ok" : "bad"
      );
      $("m-data-approved").textContent = `Data approval: ${h.anthropic_data_approved ? "Approved" : "Not approved (false)"}`;

      setMetric("m-llm", h.llm_model || "—", "mono-sm");
      $("m-embed").textContent = `${h.embedding_model || "—"} (${h.embedding_dimensions || 0}d · local)`;

      setMetric(
        "m-phoenix",
        h.phoenix_tracing ? "Active" : "Inactive",
        h.phoenix_tracing ? "ok" : "warn"
      );

      // Usage & budget
      const cost = Number(h.estimated_anthropic_cost_usd_since_start || 0);
      const budget = Number(h.live_test_budget_usd || 0.1);
      const pct = budget > 0 ? Math.min(100, Math.round((cost / budget) * 100)) : 0;
      $("m-cost").textContent = `$${cost.toFixed(6)}`;
      $("m-budget").textContent = `$${budget.toFixed(2)}`;
      $("m-budget-bar").style.width = `${pct}%`;
      $("m-embed-cost").textContent = `Embeddings: $${Number(h.embedding_api_cost_usd || 0).toFixed(2)}`;
      if (h.note) {
        $("m-note").textContent = h.note;
      }

      el.healthRaw.textContent = JSON.stringify(h, null, 2);
    } catch {
      el.sidebarStatusDot.className = "status-dot offline";
      el.sidebarStatusLabel.textContent = "Backend Offline";
      el.sidebarStatusSub.textContent = "Start: uv run python main.py";

      el.headerStatusPill.className = "status-pill offline";
      el.headerStatusPill.querySelector(".status-dot").className = "status-dot offline";
      el.headerStatusText.textContent = "Offline";

      el.healthBanner.className = "health-banner offline";
      el.healthBannerDot.className = "status-dot offline";
      el.healthBannerTitle.textContent = "Backend unreachable";
      el.healthBannerSub.textContent = "Could not connect to GET /health on http://127.0.0.1:8000.";
      el.healthRaw.textContent = "Backend unreachable.";
    } finally {
      el.refreshHealthBtn.disabled = false;
    }
  }

  // ---------- Event wiring ----------
  function bindEvents() {
    el.navItems.forEach((btn) => {
      btn.addEventListener("click", () => setView(btn.dataset.view));
    });

    document.querySelectorAll("[data-goto]").forEach((btn) => {
      btn.addEventListener("click", () => setView(btn.dataset.goto));
    });

    el.sidebarOpen.addEventListener("click", openSidebar);
    el.sidebarClose.addEventListener("click", closeSidebar);
    el.backdrop.addEventListener("click", closeSidebar);
    el.themeToggle.addEventListener("click", toggleTheme);

    // User ID controls
    el.userIdInput.addEventListener("change", () => setUserId(el.userIdInput.value));
    el.userIdInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        setUserId(el.userIdInput.value);
        el.userIdInput.blur();
      }
    });
    el.presetChips.forEach((chip) => {
      chip.addEventListener("click", () => {
        setUserId(chip.dataset.user);
        showToast(`Switched to ${chip.dataset.user}`);
      });
    });

    el.clearViewBtn.addEventListener("click", () => {
      state.messagesByUser[state.userId] = [];
      saveMessages();
      renderMessages();
      showToast(`Cleared local view for ${state.userId}`);
    });

    // Quick scenarios & starter cards
    document.querySelectorAll("[data-prompt]").forEach((btn) => {
      btn.addEventListener("click", () => sendMessage(btn.dataset.prompt));
    });

    // Chat composer
    el.chatInput.addEventListener("input", () => {
      autoResizeTextarea();
      updateComposerState();
    });
    el.chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });
    el.chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      sendMessage();
    });

    // Delegated clicks inside message list (approval buttons, copy, retry)
    el.messageList.addEventListener("click", async (e) => {
      const quick = e.target.closest("[data-quick-reply]");
      if (quick) {
        sendMessage(quick.dataset.quickReply);
        return;
      }

      const retry = e.target.closest("[data-retry]");
      if (retry) {
        sendMessage(retry.dataset.retry);
        return;
      }

      const copyBtn = e.target.closest("[data-copy-idx]");
      if (copyBtn) {
        const msg = currentMessages()[Number(copyBtn.dataset.copyIdx)];
        if (msg && navigator.clipboard) {
          try {
            await navigator.clipboard.writeText(msg.text);
            showToast("Response copied");
          } catch {
            showToast("Could not copy text");
          }
        }
      }
    });

    // RAG controls
    el.ragForm.addEventListener("submit", (e) => {
      e.preventDefault();
      runRagSearch();
    });
    el.ragSegBtns.forEach((btn) => {
      btn.addEventListener("click", () => setRagKb(btn.dataset.kb));
    });
    document.querySelectorAll("[data-rag-query]").forEach((chip) => {
      chip.addEventListener("click", () => {
        setRagKb(chip.dataset.ragKb || "");
        runRagSearch(chip.dataset.ragQuery);
      });
    });

    // Health refresh
    el.refreshHealthBtn.addEventListener("click", () => fetchHealth());
  }

  // ---------- Init ----------
  function init() {
    initTheme();
    if (API_BASE) {
      el.docsLink.href = `${API_BASE}/docs`;
    }
    setUserId(state.userId);
    bindEvents();
    updateComposerState();
    fetchHealth(true);
  }

  init();
})();
