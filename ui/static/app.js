"use strict";

(function () {
  // Security: CSRF token lives strictly in memory (never localStorage/sessionStorage).
  let csrfToken = "";
  let hostInfo = null;
  let catalog = [];
  let rawGgufs = [];
  let selectedPresetId = "";
  let activeProfile = "balanced";
  let benchmarkData = null;
  let activeRegimeId = "qwen14b_over_ram";
  let activeCompareMetric = "tps";
  let activeMatrixFilter = "all";
  let isBusy = false;
  let isStreaming = false;
  let activeAbortController = null;
  let wasPreparing = false;
  const cpuHistory = [];
  const MAX_HISTORY = 30;

  let threads = [
    {
      id: "t-1",
      title: "Chat baru",
      messages: [],
    },
  ];
  let activeThreadId = "t-1";

  // DOM refs
  const layout = document.getElementById("app-layout");
  const btnToggleSidebar = document.getElementById("btn-toggle-sidebar");
  const btnOpenSidebar = document.getElementById("btn-open-sidebar");
  const btnTheme = document.getElementById("btn-theme");
  const threadListEl = document.getElementById("thread-list");
  const sidebarModelCount = document.getElementById("sidebar-model-count");
  const hostSummary = document.getElementById("host-summary");

  const topbarModel = document.getElementById("topbar-model");
  const statusDot = document.getElementById("status-dot");
  const topTelemetryText = document.getElementById("top-telemetry-text");

  const welcomeView = document.getElementById("welcome-view");
  const welcomeContext = document.getElementById("welcome-context");
  const quickPromptsEl = document.getElementById("quick-prompts");
  const messageListEl = document.getElementById("message-list");
  const chatScroll = document.getElementById("chat-scroll");

  // Composer & popovers
  const chatForm = document.getElementById("chat-form");
  const promptInput = document.getElementById("prompt-input");
  const btnSend = document.getElementById("btn-send");
  const btnAbCompare = document.getElementById("btn-ab-compare");
  const composerHint = document.getElementById("composer-hint");
  const btnModelPicker = document.getElementById("btn-model-picker");
  const pickerDot = document.getElementById("picker-dot");
  const pickerModelName = document.getElementById("picker-model-name");
  const modelMenu = document.getElementById("model-menu");
  const modelMenuList = document.getElementById("model-menu-list");
  const btnProfilePicker = document.getElementById("btn-profile-picker");
  const pickerProfileName = document.getElementById("picker-profile-name");
  const profileMenu = document.getElementById("profile-menu");
  const btnParamsPicker = document.getElementById("btn-params-picker");
  const paramsMenu = document.getElementById("params-menu");

  // Context bars
  const modelNoticeBar = document.getElementById("model-notice-bar");
  const modelNoticeText = document.getElementById("model-notice-text");
  const modelNoticeActions = document.getElementById("model-notice-actions");
  const prepareProgressBox = document.getElementById("prepare-progress-box");
  const prepStageLabel = document.getElementById("prep-stage-label");
  const prepDetail = document.getElementById("prep-detail");
  const prepBar = document.getElementById("prep-bar");

  // Params
  const paramDraft = document.getElementById("param-draft");
  const valDraft = document.getElementById("val-draft");
  const paramAdaptive = document.getElementById("param-adaptive");
  const paramPin = document.getElementById("param-pin");
  const paramTokens = document.getElementById("param-tokens");
  const paramThreads = document.getElementById("param-threads");
  const paramTemp = document.getElementById("param-temp");

  // Inspector refs
  const tabLive = document.getElementById("tab-live");
  const tabCompare = document.getElementById("tab-compare");
  const paneLive = document.getElementById("pane-live");
  const paneCompare = document.getElementById("pane-compare");
  const cpuCoresBadge = document.getElementById("cpu-cores-badge");
  const liveCpuPct = document.getElementById("live-cpu-pct");
  const liveCpuDetail = document.getElementById("live-cpu-detail");
  const cpuBar = document.getElementById("cpu-bar");
  const cpuSparkline = document.getElementById("cpu-sparkline");
  const ramPctBadge = document.getElementById("ram-pct-badge");
  const liveRamUsed = document.getElementById("live-ram-used");
  const liveRamTotal = document.getElementById("live-ram-total");
  const ramSegActive = document.getElementById("ram-seg-active");
  const ramSegWired = document.getElementById("ram-seg-wired");
  const ramSegComp = document.getElementById("ram-seg-comp");
  const ramActiveEl = document.getElementById("ram-active");
  const ramWiredEl = document.getElementById("ram-wired");
  const ramCompEl = document.getElementById("ram-comp");
  const ramFreeEl = document.getElementById("ram-free");
  const ramSwapEl = document.getElementById("ram-swap");
  const diskFreeVal = document.getElementById("disk-free-val");
  const lastRunKind = document.getElementById("last-run-kind");
  const lastRunGrid = document.getElementById("last-run-grid");
  const sideGuideTitle = document.getElementById("side-guide-title");
  const sideGuideWhy = document.getElementById("side-guide-why");
  const sideGuideTip = document.getElementById("side-guide-tip");

  // Comparison refs
  const regimeButtons = document.getElementById("regime-buttons");
  const regimeTitle = document.getElementById("regime-title");
  const regimeVerdict = document.getElementById("regime-verdict");
  const compareBars = document.getElementById("compare-bars");
  const compareTableBody = document.getElementById("compare-table-body");
  const matrixTableBody = document.getElementById("matrix-table-body");
  const ablationTableBody = document.getElementById("ablation-table-body");

  // Modal refs
  const modelsModal = document.getElementById("models-modal");
  const modalDiskFree = document.getElementById("modal-disk-free");
  const modalCatalogList = document.getElementById("modal-catalog-list");
  const modalRawBox = document.getElementById("modal-raw-box");
  const modalRawList = document.getElementById("modal-raw-list");
  const hfAddForm = document.getElementById("hf-add-form");
  const hfRepoInput = document.getElementById("hf-repo-input");
  const btnHfSearch = document.getElementById("btn-hf-search");
  const hfSearchStatus = document.getElementById("hf-search-status");
  const hfResultsList = document.getElementById("hf-results-list");

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function getActiveThread() {
    return threads.find((t) => t.id === activeThreadId) || threads[0];
  }

  function getSelectedPreset() {
    return catalog.find((p) => p.preset_id === selectedPresetId) || catalog[0] || null;
  }

  function formatGB(mib) {
    return (Number(mib || 0) / 1024).toFixed(1) + " GB";
  }

  function formatMiB(mib) {
    if (mib === null || mib === undefined) return "-";
    const v = Number(mib);
    if (v >= 1024) return (v / 1024).toFixed(2) + " GB";
    return v.toFixed(0) + " MB";
  }

  function formatMs(ms) {
    if (ms === null || ms === undefined) return "-";
    const v = Number(ms);
    if (v >= 1000) return (v / 1000).toFixed(2) + " s";
    return v.toFixed(0) + " ms";
  }

  function closeAllPopovers() {
    modelMenu.classList.add("hidden");
    profileMenu.classList.add("hidden");
    paramsMenu.classList.add("hidden");
    btnModelPicker.setAttribute("aria-expanded", "false");
    btnProfilePicker.setAttribute("aria-expanded", "false");
  }

  async function apiGet(url) {
    const resp = await fetch(url, {
      method: "GET",
      credentials: "same-origin",
      headers: { Accept: "application/json" },
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Permintaan gagal");
    return data;
  }

  async function apiPost(url, payload) {
    const resp = await fetch(url, {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
        "X-CSRF-Token": csrfToken,
      },
      body: JSON.stringify(payload || {}),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Permintaan gagal");
    return data;
  }

  function renderSendIcon(stopMode) {
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("width", "16");
    svg.setAttribute("height", "16");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    if (stopMode) {
      const rect = document.createElementNS(svgNS, "rect");
      rect.setAttribute("x", "6");
      rect.setAttribute("y", "6");
      rect.setAttribute("width", "12");
      rect.setAttribute("height", "12");
      rect.setAttribute("rx", "2");
      rect.setAttribute("fill", "currentColor");
      svg.appendChild(rect);
      btnSend.title = "Hentikan respons";
      btnSend.setAttribute("aria-label", "Hentikan respons");
    } else {
      svg.setAttribute("fill", "none");
      svg.setAttribute("stroke", "currentColor");
      svg.setAttribute("stroke-width", "2.2");
      svg.setAttribute("stroke-linecap", "round");
      svg.setAttribute("stroke-linejoin", "round");
      const line = document.createElementNS(svgNS, "line");
      line.setAttribute("x1", "12");
      line.setAttribute("y1", "19");
      line.setAttribute("x2", "12");
      line.setAttribute("y2", "5");
      const poly = document.createElementNS(svgNS, "polyline");
      poly.setAttribute("points", "5 12 12 5 19 12");
      svg.appendChild(line);
      svg.appendChild(poly);
      btnSend.title = "Kirim pesan";
      btnSend.setAttribute("aria-label", "Kirim pesan");
    }
    btnSend.replaceChildren(svg);
  }

  function setBusyState(busy, _label, streaming) {
    isBusy = busy;
    isStreaming = Boolean(busy && streaming);
    btnSend.disabled = busy && !isStreaming;
    btnAbCompare.disabled = busy;
    renderSendIcon(isStreaming);
    statusDot.classList.toggle("busy", busy);
  }

  function switchTab(tabName) {
    const isLive = tabName === "live";
    tabLive.classList.toggle("active", isLive);
    tabCompare.classList.toggle("active", !isLive);
    tabLive.setAttribute("aria-selected", String(isLive));
    tabCompare.setAttribute("aria-selected", String(!isLive));
    paneLive.classList.toggle("active", isLive);
    paneCompare.classList.toggle("active", !isLive);
  }

  function autoResizeTextarea() {
    promptInput.style.height = "auto";
    promptInput.style.height = Math.min(180, Math.max(24, promptInput.scrollHeight)) + "px";
  }

  function applyProfile(profileKey) {
    activeProfile = profileKey;
    const labels = {
      balanced: "Seimbang",
      min_ram: "Hemat RAM",
      no_spec: "Tanpa Spec (d=0)",
    };
    pickerProfileName.textContent = labels[profileKey] || "Seimbang";

    profileMenu.querySelectorAll(".menu-option").forEach((opt) => {
      opt.classList.toggle("active", opt.dataset.profile === profileKey);
    });

    const preset = getSelectedPreset();
    if (!preset) return;
    const rec = preset.recommended_profile || {};
    if (profileKey === "balanced") {
      paramDraft.value = String(rec.draft !== undefined ? rec.draft : 4);
      paramAdaptive.checked = rec.adaptive !== undefined ? Boolean(rec.adaptive) : true;
      paramPin.value = String(preset.balanced_pin !== undefined ? preset.balanced_pin : -1);
      paramTokens.value = String(rec.n_predict || 128);
    } else if (profileKey === "min_ram") {
      paramDraft.value = "4";
      paramAdaptive.checked = true;
      paramPin.value = String(preset.min_ram_pin !== undefined ? preset.min_ram_pin : 0);
      paramTokens.value = String(rec.n_predict || 64);
    } else if (profileKey === "no_spec") {
      paramDraft.value = "0";
      paramAdaptive.checked = false;
      paramPin.value = String(preset.balanced_pin !== undefined ? preset.balanced_pin : -1);
      paramTokens.value = String(rec.n_predict || 64);
    }
    valDraft.textContent = paramDraft.value;
    updateFooterHint();
  }

  function selectPreset(presetId, syncRegime) {
    selectedPresetId = presetId;
    const preset = getSelectedPreset();
    if (!preset) return;

    applyProfile(activeProfile);
    if (syncRegime && preset.regime_id && benchmarkData) {
      activeRegimeId = preset.regime_id;
      renderBenchmarksUI();
    }
    renderSelectedModelUI();
    renderModelMenu();
  }

  function updateFooterHint() {
    const preset = getSelectedPreset();
    if (!preset) return;
    if (preset.status === "ready") {
      composerHint.textContent = `${preset.name} | L_pin=${paramPin.value} | d=${paramDraft.value} | Pure-CPU lokal`;
    } else if (preset.status === "instant") {
      composerHint.textContent = "Mode Uji Instan (0 MB unduh) | Pure-CPU lokal";
    } else {
      composerHint.textContent = `Pure-CPU lokal (GPU off) | Semua model disimpan di BitStream-CPU`;
    }
  }

  function renderSelectedModelUI() {
    const preset = getSelectedPreset();
    if (!preset) return;

    pickerModelName.textContent = preset.name.replace("-Instruct", "");
    pickerDot.className = "dot-status " + preset.status;
    topbarModel.textContent = preset.name;

    // Right sidebar guide
    sideGuideTitle.textContent = preset.name + " (" + preset.badge + ")";
    sideGuideWhy.textContent = preset.guidance_why;
    sideGuideTip.textContent = preset.guidance_tip;

    // Welcome subtitle & clean pill suggestions
    welcomeContext.textContent = `${preset.name} (${preset.badge}) - estimasi RAM ${preset.est_ram_balanced} (seimbang) atau ${preset.est_ram_min} (L_pin=0).`;
    renderQuickPrompts(preset);

    // Context bar above input when model isn't ready yet
    modelNoticeActions.replaceChildren();
    if (preset.status === "ready") {
      modelNoticeBar.classList.add("hidden");
      btnAbCompare.classList.remove("hidden");
      promptInput.placeholder = `Kirim pesan ke ${preset.name}...`;
    } else if (preset.status === "instant") {
      modelNoticeBar.classList.remove("hidden");
      modelNoticeText.textContent = "Built-in Synthetic 4L siap dijalankan langsung tanpa unduh model.";
      const b1 = el("button", "btn-solid", "Jalankan 6-Test E2E");
      b1.type = "button";
      b1.addEventListener("click", handleRunE2E);
      const b2 = el("button", "btn-subtle", "Kernel NEON vs ggml");
      b2.type = "button";
      b2.addEventListener("click", handleRunBench);
      modelNoticeActions.appendChild(b1);
      modelNoticeActions.appendChild(b2);
      btnAbCompare.classList.add("hidden");
      promptInput.placeholder = "Pilih model Qwen/Llama di bawah untuk chat, atau klik Uji 6-Test E2E...";
    } else if (preset.status === "needs_split") {
      modelNoticeBar.classList.remove("hidden");
      modelNoticeText.textContent = `File .gguf untuk ${preset.name} sudah ada di BitStream-CPU dan siap disiapkan.`;
      const bSp = el("button", "btn-solid", "Siapkan Sekarang");
      bSp.type = "button";
      bSp.addEventListener("click", () => handlePreparePreset(preset));
      modelNoticeActions.appendChild(bSp);
      btnAbCompare.classList.add("hidden");
      promptInput.placeholder = `Siapkan ${preset.name} terlebih dahulu untuk mulai chat...`;
    } else {
      modelNoticeBar.classList.remove("hidden");
      modelNoticeText.textContent = `${preset.name} (${preset.size_gib.toFixed(2)} GB) belum ada di BitStream-CPU.`;
      const bDl = el("button", "btn-solid", `Unduh (${preset.size_gib.toFixed(2)} GB)`);
      bDl.type = "button";
      bDl.addEventListener("click", () => handlePreparePreset(preset));
      const bInst = el("button", "btn-subtle", "Uji Instan 4L");
      bInst.type = "button";
      bInst.addEventListener("click", handleRunE2E);
      modelNoticeActions.appendChild(bDl);
      modelNoticeActions.appendChild(bInst);
      btnAbCompare.classList.add("hidden");
      promptInput.placeholder = `Unduh ${preset.name} atau ganti ke model lain di pemilih kiri bawah...`;
    }

    if (wasPreparing) {
      modelNoticeBar.classList.add("hidden");
    }
    updateFooterHint();
  }

  function renderQuickPrompts(preset) {
    quickPromptsEl.replaceChildren();
    const pills = [];

    if (preset.status === "ready") {
      pills.push(["Uji Banding d=4 vs d=0", handleRunAbCompare]);
      if (preset.preset_id === "sasakllm-1.5b-v7") {
        pills.push([
          "Salam semeng Basa Sasak",
          () => {
            promptInput.value = "Tabeq pelinggih, berembe carane ngucapang salam waktu semeng leq basa Sasak?";
            autoResizeTextarea();
            promptInput.focus();
          },
        ]);
        pills.push([
          "Berembe kabarmu niki?",
          () => {
            promptInput.value = "Tabeq pelinggih, berembe kabarmu niki?";
            autoResizeTextarea();
            promptInput.focus();
          },
        ]);
      } else {
        pills.push([
          "Jelaskan NVMe Direct I/O",
          () => {
            promptInput.value = "Jelaskan secara singkat bagaimana NVMe Direct I/O menghindari thrashing RAM pada LLM besar di CPU.";
            autoResizeTextarea();
            promptInput.focus();
          },
        ]);
        pills.push([
          "Tulis kode Python quicksort",
          () => {
            promptInput.value = "Tulis fungsi Python singkat untuk quicksort beserta kompleksitas waktunya.";
            autoResizeTextarea();
            promptInput.focus();
          },
        ]);
      }
    } else {
      pills.push(["Jalankan 6-Test E2E (2.6s)", handleRunE2E]);
      pills.push(["Benchmark Kernel NEON vs ggml", handleRunBench]);
      pills.push([
        "Lihat perbandingan 14B vs llama.cpp",
        () => {
          layout.classList.remove("inspector-hidden");
          switchTab("compare");
        },
      ]);
      pills.push([
        "Uji kilat Qwen2.5-0.5B (0.4 GB)",
        () => selectPreset("qwen25-0.5b", true),
      ]);
    }

    pills.forEach(([label, fn]) => {
      const btn = el("button", "quick-pill", label);
      btn.type = "button";
      btn.addEventListener("click", fn);
      quickPromptsEl.appendChild(btn);
    });
  }

  function renderModelMenu() {
    modelMenuList.replaceChildren();
    let readyCount = 0;

    catalog.forEach((item) => {
      if (item.status === "ready") readyCount += 1;
      const opt = el(
        "button",
        "menu-option" + (item.preset_id === selectedPresetId ? " active" : "")
      );
      opt.type = "button";
      opt.setAttribute("role", "option");
      opt.setAttribute("aria-selected", String(item.preset_id === selectedPresetId));
      opt.addEventListener("click", () => {
        selectPreset(item.preset_id, true);
        closeAllPopovers();
      });

      const row = el("div", "opt-row");
      const titleWrap = el("div", "opt-title-wrap");
      titleWrap.appendChild(el("span", "dot-status " + item.status));
      titleWrap.appendChild(el("span", "opt-title", item.name));
      row.appendChild(titleWrap);

      const meta = item.size_gib > 0 ? `${item.size_gib.toFixed(1)} GB` : "Instan";
      row.appendChild(el("span", "opt-meta", meta));
      opt.appendChild(row);

      opt.appendChild(el("span", "opt-sub", `${item.badge} · ${item.status_label}`));
      modelMenuList.appendChild(opt);
    });

    sidebarModelCount.textContent = `${readyCount} siap`;
    renderModelsModal();
  }

  function renderModelsModal() {
    modalCatalogList.replaceChildren();
    catalog.forEach((item) => {
      if (item.preset_id === "builtin-e2e") return;
      const row = el("div", "modal-row");
      const info = el("div", "modal-row-info");
      info.appendChild(el("div", "modal-row-title", `${item.name} (${item.size_gib.toFixed(2)} GB)`));
      info.appendChild(el("div", "modal-row-sub", `${item.badge} · RAM ${item.est_ram_balanced} · ${item.status_label}`));
      row.appendChild(info);

      if (item.status === "ready") {
        const bUse = el("button", "btn-subtle", "Pakai");
        bUse.type = "button";
        bUse.addEventListener("click", () => {
          selectPreset(item.preset_id, true);
          modelsModal.classList.add("hidden");
        });
        row.appendChild(bUse);
      } else {
        const lbl = item.status === "needs_split" ? "Siapkan" : "Unduh";
        const bPrep = el("button", "btn-solid", lbl);
        bPrep.type = "button";
        bPrep.addEventListener("click", () => {
          selectPreset(item.preset_id, true);
          modelsModal.classList.add("hidden");
          handlePreparePreset(item);
        });
        row.appendChild(bPrep);
      }
      modalCatalogList.appendChild(row);
    });

    modalRawList.replaceChildren();
    if (rawGgufs.length > 0) {
      modalRawBox.classList.remove("hidden");
      rawGgufs.forEach((g) => {
        const row = el("div", "modal-row");
        const info = el("div", "modal-row-info");
        info.appendChild(el("div", "modal-row-title", g.filename));
        info.appendChild(el("div", "modal-row-sub", `${(g.size_mib / 1024).toFixed(2)} GB · perlu disiapkan`));
        row.appendChild(info);
        const bSp = el("button", "btn-solid", "Siapkan");
        bSp.type = "button";
        bSp.addEventListener("click", () => {
          modelsModal.classList.add("hidden");
          handleSplitGguf(g.filename);
        });
        row.appendChild(bSp);
        modalRawList.appendChild(row);
      });
    } else {
      modalRawBox.classList.add("hidden");
    }
  }

  function saveChats() {
    if (!csrfToken) return;
    apiPost("/api/chats", {
      threads: threads,
      active_thread_id: activeThreadId,
    }).catch(() => {});
  }

  async function loadSavedChats() {
    try {
      const saved = await apiGet("/api/chats");
      if (saved && Array.isArray(saved.threads) && saved.threads.length > 0) {
        threads = saved.threads;
        activeThreadId = saved.active_thread_id || threads[0].id;
        renderThreadList();
        renderMessages();
      }
    } catch (_err) {
      // Fall back to empty default thread
    }
  }

  function renderThreadList() {
    threadListEl.replaceChildren();
    threads.forEach((t) => {
      const row = el("div", "thread-row" + (t.id === activeThreadId ? " active" : ""));
      const btn = el("button", "thread-item", t.title);
      btn.type = "button";
      btn.addEventListener("click", () => {
        activeThreadId = t.id;
        renderThreadList();
        renderMessages();
        saveChats();
      });
      row.appendChild(btn);

      if (threads.length > 1 || t.messages.length > 0) {
        const del = el("button", "thread-del", "x");
        del.type = "button";
        del.title = "Hapus percakapan";
        del.setAttribute("aria-label", "Hapus percakapan");
        del.addEventListener("click", (evt) => {
          evt.stopPropagation();
          threads = threads.filter((item) => item.id !== t.id);
          if (threads.length === 0) {
            threads = [{ id: "t-" + Date.now(), title: "Chat baru", messages: [] }];
          }
          if (activeThreadId === t.id) {
            activeThreadId = threads[0].id;
          }
          renderThreadList();
          renderMessages();
          saveChats();
        });
        row.appendChild(del);
      }

      threadListEl.appendChild(row);
    });
  }

  function buildMetaLine(tel) {
    if (!tel) return null;
    const parts = [];
    if (tel.wall_ms !== undefined) parts.push(`Waktu ${formatMs(tel.wall_ms)}`);
    if (tel.tps !== undefined) parts.push(`${Number(tel.tps).toFixed(2)} tok/s`);
    if (tel.ttft_ms !== undefined) parts.push(`TTFT ${formatMs(tel.ttft_ms)}`);
    if (tel.peak_cpu_pct !== undefined) parts.push(`CPU ${Number(tel.peak_cpu_pct).toFixed(0)}%`);
    if (tel.phys_mib !== undefined) {
      parts.push(`RAM ${formatMiB(tel.phys_mib)}`);
    } else if (tel.peak_rss_mib !== undefined) {
      parts.push(`RSS ${formatMiB(tel.peak_rss_mib)}`);
    }
    if (tel.kdisk_gb_tok !== undefined) parts.push(`SSD ${Number(tel.kdisk_gb_tok).toFixed(2)} GB/t`);
    if (tel.alpha !== undefined && tel.alpha !== null) parts.push(`alpha ${Number(tel.alpha).toFixed(2)}`);
    parts.push("GPU 0%");

    const line = el("div", "msg-meta");
    parts.forEach((p) => line.appendChild(el("span", "", p)));
    return line;
  }

  function buildAbSummary(ab) {
    const box = el("div", "ab-summary");
    const items = [
      [
        "Speedup (d=4 vs d=0)",
        `${ab.speedup_x}x`,
        `${Number(ab.speculative.tps || 0).toFixed(2)} vs ${Number(ab.baseline_d0.tps || 0).toFixed(2)} tok/s`,
      ],
      [
        "Penghematan SSD I/O",
        `-${ab.io_reduction_pct}%`,
        `${Number(ab.speculative.kdisk_gb_tok || 0).toFixed(2)} vs ${Number(ab.baseline_d0.kdisk_gb_tok || 0).toFixed(2)} GB/t`,
      ],
      [
        "RAM & CPU",
        formatMiB(ab.speculative.phys_mib || ab.speculative.peak_rss_mib || 0),
        `Peak CPU ${Number(ab.speculative.peak_cpu_pct || 0).toFixed(0)}%`,
      ],
    ];
    items.forEach(([lbl, val, sub]) => {
      const cell = el("div");
      cell.appendChild(el("span", "ab-stat-label", lbl));
      cell.appendChild(el("span", "ab-stat-val", val));
      cell.appendChild(el("span", "ab-stat-sub", sub));
      box.appendChild(cell);
    });
    return box;
  }

  function renderMessages() {
    const thread = getActiveThread();
    messageListEl.replaceChildren();
    if (!thread || thread.messages.length === 0) {
      welcomeView.classList.remove("hidden");
      return;
    }
    welcomeView.classList.add("hidden");

    thread.messages.forEach((msg) => {
      const row = el("article", "msg " + msg.role);
      if (msg.role === "assistant" && msg.sourceLabel) {
        row.appendChild(el("div", "msg-source", msg.sourceLabel));
      }
      if (msg.abResult) {
        row.appendChild(buildAbSummary(msg.abResult));
      }
      row.appendChild(el("div", "msg-body" + (msg.mono ? " mono-log" : "") + (msg.streaming ? " typing" : ""), msg.content));
      if (msg.telemetry) {
        const meta = buildMetaLine(msg.telemetry);
        if (meta) row.appendChild(meta);
      }
      messageListEl.appendChild(row);
    });

    chatScroll.scrollTop = chatScroll.scrollHeight;
  }

  function renderLastRunCard(tel) {
    lastRunGrid.replaceChildren();
    if (!tel) {
      lastRunKind.textContent = "belum ada";
      lastRunGrid.appendChild(
        el("p", "empty-note", "Jalankan chat atau uji hardware untuk melihat waktu, CPU, RAM proses, dan I/O SSD.")
      );
      return;
    }

    lastRunKind.textContent = tel.kind === "chat" ? "chat" : (tel.kind === "e2e" ? "6-test E2E" : "kernel");
    const rows = [
      ["Waktu total", formatMs(tel.wall_ms)],
      ["Peak CPU proses", `${Number(tel.peak_cpu_pct || 0).toFixed(1)}%`],
      ["RAM proses", formatMiB(tel.phys_mib || tel.peak_rss_mib || 0)],
      ["RAM sistem", `${Number(tel.host_ram_pct || 0).toFixed(1)}%`],
    ];
    if (tel.tps !== undefined) rows.push(["Kecepatan", `${Number(tel.tps).toFixed(2)} tok/s`]);
    if (tel.ttft_ms !== undefined) rows.push(["TTFT", formatMs(tel.ttft_ms)]);
    if (tel.p50_ms !== undefined) rows.push(["P50 ITL", formatMs(tel.p50_ms)]);
    if (tel.kdisk_gb_tok !== undefined) rows.push(["Disk I/O", `${Number(tel.kdisk_gb_tok).toFixed(3)} GB/t`]);
    if (tel.alpha !== undefined && tel.alpha !== null) rows.push(["Acceptance alpha", Number(tel.alpha).toFixed(3)]);

    rows.forEach(([k, v]) => {
      const r = el("div", "lr-row");
      r.appendChild(el("span", "", k));
      r.appendChild(el("span", "", v));
      lastRunGrid.appendChild(r);
    });
  }

  function renderCpuSparkline() {
    const svgNS = "http://www.w3.org/2000/svg";
    const w = 320;
    const h = 34;
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("width", "100%");
    svg.setAttribute("height", "100%");
    svg.setAttribute("preserveAspectRatio", "none");

    if (cpuHistory.length >= 2) {
      const step = w / (MAX_HISTORY - 1);
      const offset = MAX_HISTORY - cpuHistory.length;
      const pts = cpuHistory.map((val, idx) => {
        const x = ((idx + offset) * step).toFixed(1);
        const y = (h - (Math.min(100, Math.max(0, val)) / 100) * (h - 6) - 3).toFixed(1);
        return `${x},${y}`;
      });
      const line = document.createElementNS(svgNS, "polyline");
      line.setAttribute("points", pts.join(" "));
      line.setAttribute("fill", "none");
      line.setAttribute("stroke", "currentColor");
      line.setAttribute("stroke-opacity", "0.55");
      line.setAttribute("stroke-width", "1.5");
      svg.appendChild(line);
    }

    cpuSparkline.replaceChildren(svg);
  }

  function renderPrepareProgress(prep) {
    if (!prep) return;
    if (prep.running) {
      wasPreparing = true;
      prepareProgressBox.classList.remove("hidden");
      modelNoticeBar.classList.add("hidden");
      prepStageLabel.textContent = prep.message || "Menyiapkan model...";
      prepBar.style.width = `${Math.min(100, Math.max(4, prep.progress_pct || 0))}%`;
      if (prep.stage === "downloading") {
        prepDetail.textContent = `${prep.progress_pct.toFixed(0)}% · ${prep.speed_mb_s.toFixed(1)} MB/s`;
      } else {
        prepDetail.textContent = "Menyiapkan model...";
      }
    } else if (wasPreparing) {
      wasPreparing = false;
      prepareProgressBox.classList.add("hidden");
      refreshSession().catch(() => {});
      if (prep.stage === "done") {
        appendMessage("assistant", `${prep.message} Tersimpan di BitStream-CPU.`, {
          sourceLabel: "BitStream-CPU",
          isSystemNote: true,
        });
      } else if (prep.error) {
        appendMessage("assistant", prep.error, { sourceLabel: "BitStream-CPU", isSystemNote: true });
      }
    }
  }

  async function pollTelemetry() {
    try {
      const data = await apiGet("/api/telemetry");
      const cpu = data.cpu;
      const ram = data.ram;

      topTelemetryText.textContent = `CPU ${cpu.used_pct.toFixed(0)}% · RAM ${(ram.used_mib / 1024).toFixed(1)}/${(ram.total_mib / 1024).toFixed(0)} GB`;
      cpuCoresBadge.textContent = `${cpu.cores} core · GPU off`;
      liveCpuPct.textContent = `${cpu.used_pct.toFixed(1)}%`;
      liveCpuDetail.textContent = `load ${cpu.load_1m.toFixed(2)}`;
      cpuBar.style.width = `${Math.min(100, Math.max(0, cpu.used_pct))}%`;

      cpuHistory.push(cpu.used_pct);
      if (cpuHistory.length > MAX_HISTORY) cpuHistory.shift();
      renderCpuSparkline();

      const tot = Math.max(1, ram.total_mib);
      ramPctBadge.textContent = `${ram.used_pct.toFixed(0)}%`;
      liveRamUsed.textContent = formatGB(ram.used_mib);
      liveRamTotal.textContent = `/ ${formatGB(ram.total_mib)}`;

      ramSegActive.style.width = `${Math.min(100, (ram.active_mib / tot) * 100)}%`;
      ramSegWired.style.width = `${Math.min(100, (ram.wired_mib / tot) * 100)}%`;
      ramSegComp.style.width = `${Math.min(100, (ram.compressed_mib / tot) * 100)}%`;

      ramActiveEl.textContent = formatMiB(ram.active_mib);
      ramWiredEl.textContent = formatMiB(ram.wired_mib);
      ramCompEl.textContent = formatMiB(ram.compressed_mib);
      ramFreeEl.textContent = formatMiB(ram.free_mib);
      ramSwapEl.textContent = formatMiB(ram.swap_used_mib);

      if (data.prepare_job) renderPrepareProgress(data.prepare_job);
      if (data.last_run) renderLastRunCard(data.last_run);
    } catch (_err) {
      // Retry next interval
    }
  }

  function renderBenchmarksUI() {
    if (!benchmarkData) return;

    regimeButtons.replaceChildren();
    benchmarkData.regimes.forEach((reg) => {
      const btn = el("button", "seg-btn" + (reg.id === activeRegimeId ? " active" : ""), reg.short_label);
      btn.type = "button";
      btn.addEventListener("click", () => {
        activeRegimeId = reg.id;
        renderBenchmarksUI();
      });
      regimeButtons.appendChild(btn);
    });

    const regime = benchmarkData.regimes.find((r) => r.id === activeRegimeId) || benchmarkData.regimes[0];
    regimeTitle.textContent = regime.title;
    regimeVerdict.textContent = regime.verdict;

    const meta = {
      tps: { unit: "tok/s", dec: 2 },
      ram_mib: { unit: "MB", dec: 0 },
      kdisk_gb_tok: { unit: "GB/t", dec: 2 },
      p50_ms: { unit: "ms", dec: 0 },
    }[activeCompareMetric];

    const vals = regime.entries
      .map((e) => e[activeCompareMetric])
      .filter((v) => v !== null && v !== undefined && Number(v) >= 0);
    const maxVal = Math.max(0.001, ...vals);

    compareBars.replaceChildren();
    regime.entries.forEach((entry) => {
      const v = entry[activeCompareMetric];
      const row = el("div", "cbar-row");
      const top = el("div", "cbar-top");
      top.appendChild(el("span", "cbar-name" + (entry.is_ours ? " ours" : ""), entry.name));
      top.appendChild(
        el("span", "cbar-val", v === null || v === undefined ? "-" : `${Number(v).toFixed(meta.dec)} ${meta.unit}`)
      );
      row.appendChild(top);
      const track = el("div", "cbar-track");
      const fill = el("div", "cbar-fill" + (entry.is_ours ? " ours" : ""));
      fill.style.width = v === null || v === undefined ? "0%" : `${Math.max(3, (Number(v) / maxVal) * 100)}%`;
      track.appendChild(fill);
      row.appendChild(track);
      compareBars.appendChild(row);
    });

    compareTableBody.replaceChildren();
    regime.entries.forEach((entry) => {
      const tr = el("tr", entry.is_ours ? "ours" : "");
      tr.appendChild(el("td", "", entry.name));
      tr.appendChild(el("td", "num", Number(entry.tps).toFixed(2)));
      tr.appendChild(el("td", "num", formatMiB(entry.ram_mib)));
      tr.appendChild(
        el("td", "num", entry.kdisk_gb_tok === null || entry.kdisk_gb_tok === undefined ? "-" : Number(entry.kdisk_gb_tok).toFixed(2))
      );
      tr.appendChild(el("td", "num", entry.ppl ? Number(entry.ppl).toFixed(2) : "-"));
      compareTableBody.appendChild(tr);
    });

    renderMatrixTable();

    ablationTableBody.replaceChildren();
    (benchmarkData.ablation_7b || []).forEach((ab) => {
      const isOurs = ab.variant.startsWith("D:") || ab.variant.startsWith("E:");
      const tr = el("tr", isOurs ? "ours" : "");
      tr.appendChild(el("td", "", ab.variant));
      tr.appendChild(el("td", "num", ab.tps.toFixed(2)));
      tr.appendChild(el("td", "num", ab.p50_ms.toFixed(0)));
      tr.appendChild(el("td", "num", ab.kdisk_gb_tok.toFixed(2)));
      ablationTableBody.appendChild(tr);
    });
  }

  function renderMatrixTable() {
    if (!benchmarkData) return;
    matrixTableBody.replaceChildren();
    const list = (benchmarkData.frameworks_matrix || []).filter((fw) => {
      if (activeMatrixFilter === "pure_cpu") return fw.pure_cpu;
      if (activeMatrixFilter === "over_ram_nvme") return fw.over_ram_nvme;
      return true;
    });
    list.forEach((fw) => {
      const tr = el("tr", fw.is_ours ? "ours" : "");
      tr.appendChild(el("td", "", `${fw.name}`));
      [fw.pure_cpu, fw.over_ram_nvme, fw.training_free, fw.self_spec].forEach((flag) => {
        tr.appendChild(el("td", "ctr", flag ? "Ya" : "-"));
      });
      matrixTableBody.appendChild(tr);
    });
  }

  function appendMessage(role, content, extra) {
    const thread = getActiveThread();
    if (thread.messages.length === 0 && role === "user") {
      thread.title = content.slice(0, 30) + (content.length > 30 ? "..." : "");
      renderThreadList();
    }
    thread.messages.push(Object.assign({ role, content }, extra || {}));
    renderMessages();
    saveChats();
  }

  function resetHfSearchUI() {
    hfSearchStatus.textContent = "";
    hfSearchStatus.classList.remove("error");
    hfSearchStatus.classList.add("hidden");
    hfResultsList.replaceChildren();
    hfResultsList.classList.add("hidden");
  }

  function showHfStatus(message, isError) {
    hfSearchStatus.textContent = message;
    hfSearchStatus.classList.toggle("error", Boolean(isError));
    hfSearchStatus.classList.remove("hidden");
  }

  async function handleHfSearch(evt) {
    evt.preventDefault();
    const repoId = hfRepoInput.value.trim();
    if (!repoId) {
      showHfStatus("Masukkan ID repositori Hugging Face terlebih dahulu (mis. Qwen/Qwen2.5-1.5B-Instruct-GGUF).", true);
      return;
    }

    btnHfSearch.disabled = true;
    btnHfSearch.textContent = "Mencari...";
    hfResultsList.replaceChildren();
    hfResultsList.classList.add("hidden");
    showHfStatus(`Memeriksa repositori ${repoId} di Hugging Face...`, false);

    try {
      const resp = await apiPost("/api/hf-inspect", { repo_id: repoId });
      const files = Array.isArray(resp.gguf_files) ? resp.gguf_files : [];
      if (files.length === 0) {
        if (resp.has_adapter) {
          showHfStatus(
            `Repositori "${resp.repo_id}" berisi adapter/safetensors tanpa file .gguf. Gunakan ID repositori versi GGUF (mis. *-GGUF).`,
            true
          );
        } else {
          showHfStatus(`Tidak ditemukan file .gguf tunggal di repositori "${resp.repo_id}".`, true);
        }
        return;
      }

      showHfStatus(`Ditemukan ${files.length} file .gguf di ${resp.repo_id}. Pilih satu untuk diunduh:`, false);
      hfResultsList.replaceChildren();
      files.forEach((f) => {
        const row = el("div", "modal-row");
        const info = el("div", "modal-row-info");
        info.appendChild(el("div", "hf-file-title", f.basename));
        const sizeTxt = f.size_gib > 0 ? `${Number(f.size_gib).toFixed(2)} GB` : "Ukuran otomatis";
        const subTxt = f.recommended ? `${sizeTxt} · Disarankan` : sizeTxt;
        info.appendChild(el("div", "modal-row-sub", subTxt));
        row.appendChild(info);

        const bDl = el("button", "btn-solid", "Unduh");
        bDl.type = "button";
        bDl.addEventListener("click", () => handlePrepareHfModel(resp.repo_id, f, bDl));
        row.appendChild(bDl);
        hfResultsList.appendChild(row);
      });
      hfResultsList.classList.remove("hidden");
    } catch (err) {
      showHfStatus(err.message || "Gagal memeriksa repositori Hugging Face.", true);
    } finally {
      btnHfSearch.disabled = false;
      btnHfSearch.textContent = "Cari";
    }
  }

  async function handlePrepareHfModel(repoId, fileInfo, triggerBtn) {
    if (triggerBtn) {
      triggerBtn.disabled = true;
      triggerBtn.textContent = "Memulai...";
    }
    try {
      const resp = await apiPost("/api/prepare-hf-model", {
        repo_id: repoId,
        filename: fileInfo.filename,
      });
      hfRepoInput.value = "";
      resetHfSearchUI();
      modelsModal.classList.add("hidden");

      wasPreparing = true;
      prepareProgressBox.classList.remove("hidden");
      modelNoticeBar.classList.add("hidden");
      prepStageLabel.textContent = `Menyiapkan ${fileInfo.basename}...`;

      if (resp.preset_id) {
        selectedPresetId = resp.preset_id;
      }
      await refreshSession();
      if (resp.preset_id) {
        selectPreset(resp.preset_id, true);
      }
      pollTelemetry();
    } catch (err) {
      showHfStatus(`Tidak dapat memulai unduhan: ${err.message}`, true);
      if (triggerBtn) {
        triggerBtn.disabled = false;
        triggerBtn.textContent = "Unduh";
      }
    }
  }

  async function handlePreparePreset(preset) {
    if (!preset || preset.preset_id === "builtin-e2e") return;
    try {
      await apiPost("/api/prepare-model", { preset_id: preset.preset_id, keep_raw: false });
      wasPreparing = true;
      prepareProgressBox.classList.remove("hidden");
      modelNoticeBar.classList.add("hidden");
      prepStageLabel.textContent = `Menyiapkan ${preset.name}...`;
      pollTelemetry();
    } catch (err) {
      appendMessage("assistant", `Tidak dapat menyiapkan model: ${err.message}`, {
        sourceLabel: "BitStream-CPU",
        isSystemNote: true,
      });
    }
  }

  async function handleChatSubmit(evt) {
    evt.preventDefault();
    if (isStreaming && activeAbortController) {
      activeAbortController.abort();
      return;
    }
    if (isBusy) return;
    const text = promptInput.value.trim();
    if (!text) return;

    const preset = getSelectedPreset();
    if (!preset || preset.status !== "ready") {
      appendMessage("user", text);
      appendMessage(
        "assistant",
        preset && preset.status === "instant"
          ? "Model aktif adalah Built-in Synthetic 4L (khusus uji 6-Test E2E & kernel). Pilih model Qwen atau Llama di pemilih model kiri bawah lalu unduh untuk mulai chat."
          : `Model ${preset ? preset.name : "terpilih"} belum siap di BitStream-CPU. Klik tombol Unduh di atas kotak input untuk menyiapkannya.`,
        { sourceLabel: "BitStream-CPU", isSystemNote: true }
      );
      promptInput.value = "";
      autoResizeTextarea();
      return;
    }

    promptInput.value = "";
    autoResizeTextarea();
    appendMessage("user", text);

    const thread = getActiveThread();
    const historyPayload = thread.messages
      .filter((m) => !m.isSystemNote)
      .map((m) => ({ role: m.role, content: m.content }));

    const assistantMsg = {
      role: "assistant",
      sourceLabel: preset.name,
      content: "",
      streaming: true,
    };
    thread.messages.push(assistantMsg);
    renderMessages();

    const rows = messageListEl.querySelectorAll(".msg.assistant");
    const liveRow = rows[rows.length - 1];
    const bodyNode = liveRow ? liveRow.querySelector(".msg-body") : null;

    let pendingChars = "";
    let displayedText = "";
    let streamFinished = false;
    let finalTelemetry = null;
    let finalReply = "";
    let streamErr = "";
    let stoppedByUser = false;

    const typeTimer = window.setInterval(() => {
      if (pendingChars.length === 0) return;
      const step = pendingChars.length > 40 ? 4 : (pendingChars.length > 16 ? 2 : 1);
      displayedText += pendingChars.slice(0, step);
      pendingChars = pendingChars.slice(step);
      assistantMsg.content = displayedText;
      if (bodyNode) {
        bodyNode.textContent = displayedText;
      }
      chatScroll.scrollTop = chatScroll.scrollHeight;
    }, 16);

    activeAbortController = new AbortController();
    setBusyState(true, `Menjalankan ${preset.name} di CPU...`, true);

    try {
      const resp = await fetch("/api/chat-stream", {
        method: "POST",
        credentials: "same-origin",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
          "X-CSRF-Token": csrfToken,
        },
        body: JSON.stringify({
          model_id: preset.model_id,
          messages: historyPayload,
          n_predict: Number(paramTokens.value),
          draft: Number(paramDraft.value),
          adaptive: Boolean(paramAdaptive.checked),
          pin: Number(paramPin.value),
          threads: Number(paramThreads.value),
          temp: Number(paramTemp.value),
        }),
        signal: activeAbortController.signal,
      });

      if (!resp.ok) {
        let msg = "Gagal menjalankan inferensi";
        try {
          const errData = await resp.json();
          if (errData && errData.error) msg = errData.error;
        } catch (_e) {
          // ignore parse error
        }
        throw new Error(msg);
      }

      if (!resp.body) {
        throw new Error("Streaming tidak didukung browser ini");
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let sseBuf = "";

      while (true) {
        const chunk = await reader.read();
        if (chunk.done) break;
        sseBuf += decoder.decode(chunk.value, { stream: true });
        const events = sseBuf.split("\n\n");
        sseBuf = events.pop() || "";
        for (const ev of events) {
          const lines = ev.split("\n");
          for (const ln of lines) {
            if (!ln.startsWith("data: ")) continue;
            let obj = null;
            try {
              obj = JSON.parse(ln.slice(6));
            } catch (_e) {
              continue;
            }
            if (!obj) continue;
            if (obj.type === "token" && obj.text) {
              pendingChars += String(obj.text);
            } else if (obj.type === "done") {
              streamFinished = true;
              finalReply = String(obj.reply || "");
              finalTelemetry = obj.telemetry || null;
            } else if (obj.type === "error") {
              streamErr = String(obj.error || "Terjadi kesalahan");
            }
          }
        }
      }

      // Let remaining queued characters finish typing smoothly (max ~1.2s)
      const drainStart = Date.now();
      while (pendingChars.length > 0 && Date.now() - drainStart < 1200) {
        await new Promise((r) => window.setTimeout(r, 25));
      }
      if (pendingChars.length > 0) {
        displayedText += pendingChars;
        pendingChars = "";
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        stoppedByUser = true;
      } else {
        streamErr = err && err.message ? err.message : "Gagal menjalankan inferensi";
      }
    } finally {
      window.clearInterval(typeTimer);
      activeAbortController = null;
      assistantMsg.streaming = false;

      if (streamErr) {
        assistantMsg.content = `Gagal menjalankan inferensi: ${streamErr}`;
        assistantMsg.isSystemNote = true;
      } else if (stoppedByUser) {
        const trimmed = (displayedText + pendingChars).trim();
        assistantMsg.content = trimmed ? trimmed + " [dihentikan]" : "(Dihentikan oleh pengguna)";
      } else {
        assistantMsg.content = (finalReply || displayedText).trim() || "(Tidak ada teks dihasilkan)";
        if (finalTelemetry) {
          assistantMsg.telemetry = finalTelemetry;
          renderLastRunCard(finalTelemetry);
        }
      }

      renderMessages();
      saveChats();
      setBusyState(false, "", false);
      pollTelemetry();
    }
  }

  async function handleRunAbCompare() {
    if (isBusy) return;
    const preset = getSelectedPreset();
    if (!preset || preset.status !== "ready") return;
    const customPrompt = promptInput.value.trim();
    appendMessage("user", `Uji banding live ${preset.name}: Spec d=${Math.max(1, Number(paramDraft.value) || 4)} vs d=0`, {
      isSystemNote: true,
    });
    setBusyState(true, `Menguji d=0 lalu d=${Math.max(1, Number(paramDraft.value) || 4)} pada ${preset.name}...`);
    try {
      const resp = await apiPost("/api/ab-compare", {
        model_id: preset.model_id,
        prompt: customPrompt,
        n_predict: Math.min(64, Math.max(24, Number(paramTokens.value) || 48)),
        draft: Math.max(1, Number(paramDraft.value) || 4),
        adaptive: Boolean(paramAdaptive.checked),
        pin: Number(paramPin.value),
        threads: Number(paramThreads.value),
      });
      appendMessage("assistant", resp.reply, {
        sourceLabel: `${preset.name} (Uji Banding Live)`,
        telemetry: resp.speculative,
        abResult: resp,
        isSystemNote: true,
      });
      renderLastRunCard(resp.speculative);
      pollTelemetry();
    } catch (err) {
      appendMessage("assistant", `Uji banding gagal: ${err.message}`, {
        sourceLabel: "BitStream-CPU",
        isSystemNote: true,
      });
    } finally {
      setBusyState(false);
    }
  }

  async function handleRunE2E() {
    if (isBusy) return;
    appendMessage("user", "Jalankan uji hardware 6-Test End-to-End BitStream-CPU", { isSystemNote: true });
    setBusyState(true, "Menjalankan bin/llama-bitstream-e2e...");
    try {
      const resp = await apiPost("/api/run-e2e", {});
      appendMessage("assistant", resp.raw_output.trim(), {
        sourceLabel: "BitStream-CPU (6-Test E2E)",
        telemetry: resp.telemetry,
        mono: true,
        isSystemNote: true,
      });
      renderLastRunCard(resp.telemetry);
      pollTelemetry();
    } catch (err) {
      appendMessage("assistant", `Uji E2E gagal: ${err.message}`, { sourceLabel: "BitStream-CPU", isSystemNote: true });
    } finally {
      setBusyState(false);
    }
  }

  async function handleRunBench() {
    if (isBusy) return;
    const t = Number(paramThreads.value) || 4;
    appendMessage("user", `Jalankan benchmark kernel ARM NEON Shared-LUT vs ggml (threads=${t})`, { isSystemNote: true });
    setBusyState(true, `Menjalankan bin/llama-bitstream-bench (t=${t})...`);
    try {
      const resp = await apiPost("/api/run-bench", { threads: t });
      appendMessage("assistant", resp.raw_output.trim(), {
        sourceLabel: "BitStream-CPU (Kernel NEON vs ggml)",
        telemetry: resp.telemetry,
        mono: true,
        isSystemNote: true,
      });
      renderLastRunCard(resp.telemetry);
      pollTelemetry();
    } catch (err) {
      appendMessage("assistant", `Benchmark gagal: ${err.message}`, { sourceLabel: "BitStream-CPU", isSystemNote: true });
    } finally {
      setBusyState(false);
    }
  }

  async function handleSplitGguf(filename) {
    if (isBusy) return;
    setBusyState(true, `Memecah ${filename} ke BP2+2-K...`);
    try {
      const resp = await apiPost("/api/split", { filename, lambda: 0.15, iter: 6 });
      catalog = resp.catalog || catalog;
      rawGgufs = resp.raw_ggufs || [];
      renderModelMenu();
      renderSelectedModelUI();
      appendMessage(
        "assistant",
        `Berhasil split ${filename} -> ${resp.created_id} (${formatMs(resp.wall_ms)}, Peak RSS ${resp.peak_rss_mib} MB).`,
        { sourceLabel: "BitStream-CPU", isSystemNote: true }
      );
    } catch (err) {
      appendMessage("assistant", `Gagal split: ${err.message}`, { sourceLabel: "BitStream-CPU", isSystemNote: true });
    } finally {
      setBusyState(false);
    }
  }

  async function refreshSession() {
    const sess = await apiGet("/api/session");
    csrfToken = sess.csrf_token || "";
    hostInfo = sess.host;
    catalog = sess.catalog || [];
    rawGgufs = sess.raw_ggufs || [];

    if (hostInfo) {
      hostSummary.textContent = `${hostInfo.cpu_brand} · ${(hostInfo.ram_total_mib / 1024).toFixed(0)} GB RAM`;
      diskFreeVal.textContent = `${hostInfo.disk_free_gib} GB`;
      modalDiskFree.textContent = `${hostInfo.disk_free_gib} GB`;
      paramThreads.max = String(Math.max(1, hostInfo.cpu_cores));
    }

    if (!selectedPresetId || !catalog.some((c) => c.preset_id === selectedPresetId)) {
      const ready = catalog.find((c) => c.status === "ready");
      selectedPresetId = ready ? ready.preset_id : (catalog.find((c) => c.preset_id === "qwen25-14b") ? "qwen25-14b" : (catalog[0] ? catalog[0].preset_id : ""));
    }
    renderModelMenu();
    renderSelectedModelUI();
  }

  function wireEvents() {
    btnToggleSidebar.addEventListener("click", () => {
      layout.classList.add("sidebar-hidden");
      btnOpenSidebar.classList.remove("hidden");
    });

    btnOpenSidebar.addEventListener("click", () => {
      layout.classList.remove("sidebar-hidden");
      btnOpenSidebar.classList.add("hidden");
    });

    document.getElementById("btn-toggle-inspector").addEventListener("click", () => {
      layout.classList.toggle("inspector-hidden");
    });

    btnTheme.addEventListener("click", () => {
      const cur = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = cur;
    });

    document.getElementById("btn-new-chat").addEventListener("click", () => {
      const id = "t-" + Date.now();
      threads.unshift({ id, title: "Chat baru", messages: [] });
      activeThreadId = id;
      renderThreadList();
      renderMessages();
      saveChats();
      promptInput.focus();
    });

    document.getElementById("btn-open-models").addEventListener("click", () => {
      refreshSession().catch(() => {});
      if (hfResultsList.children.length === 0) {
        resetHfSearchUI();
      }
      modelsModal.classList.remove("hidden");
      hfRepoInput.focus();
    });

    document.getElementById("btn-close-modal").addEventListener("click", () => {
      modelsModal.classList.add("hidden");
    });

    modelsModal.addEventListener("click", (evt) => {
      if (evt.target === modelsModal) modelsModal.classList.add("hidden");
    });

    hfAddForm.addEventListener("submit", handleHfSearch);

    document.getElementById("btn-refresh-models").addEventListener("click", () => {
      refreshSession().catch(() => {});
    });

    btnModelPicker.addEventListener("click", (evt) => {
      evt.stopPropagation();
      const willOpen = modelMenu.classList.contains("hidden");
      closeAllPopovers();
      if (willOpen) {
        modelMenu.classList.remove("hidden");
        btnModelPicker.setAttribute("aria-expanded", "true");
      }
    });

    btnProfilePicker.addEventListener("click", (evt) => {
      evt.stopPropagation();
      const willOpen = profileMenu.classList.contains("hidden");
      closeAllPopovers();
      if (willOpen) {
        profileMenu.classList.remove("hidden");
        btnProfilePicker.setAttribute("aria-expanded", "true");
      }
    });

    btnParamsPicker.addEventListener("click", (evt) => {
      evt.stopPropagation();
      const willOpen = paramsMenu.classList.contains("hidden");
      closeAllPopovers();
      if (willOpen) paramsMenu.classList.remove("hidden");
    });

    document.addEventListener("click", (evt) => {
      if (!evt.target.closest(".popover-anchor")) closeAllPopovers();
    });

    profileMenu.querySelectorAll(".menu-option").forEach((opt) => {
      opt.addEventListener("click", () => {
        applyProfile(opt.dataset.profile || "balanced");
        closeAllPopovers();
      });
    });

    paramDraft.addEventListener("input", () => {
      valDraft.textContent = paramDraft.value;
      updateFooterHint();
    });

    document.getElementById("btn-cancel-prepare").addEventListener("click", () => {
      apiPost("/api/cancel-prepare", {}).catch(() => {});
    });

    btnAbCompare.addEventListener("click", handleRunAbCompare);
    promptInput.addEventListener("input", autoResizeTextarea);

    chatForm.addEventListener("submit", handleChatSubmit);
    promptInput.addEventListener("keydown", (evt) => {
      if (evt.key === "Enter" && !evt.shiftKey) {
        evt.preventDefault();
        handleChatSubmit(evt);
      }
    });

    tabLive.addEventListener("click", () => switchTab("live"));
    tabCompare.addEventListener("click", () => switchTab("compare"));

    document.querySelectorAll("#metric-switcher .mtab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#metric-switcher .mtab").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        activeCompareMetric = btn.dataset.metric || "tps";
        renderBenchmarksUI();
      });
    });

    document.querySelectorAll("#matrix-filter .mtab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#matrix-filter .mtab").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        activeMatrixFilter = btn.dataset.filter || "all";
        renderMatrixTable();
      });
    });
  }

  async function init() {
    wireEvents();
    renderThreadList();
    renderMessages();
    try {
      await refreshSession();
      await loadSavedChats();
      benchmarkData = await apiGet("/api/benchmarks");
      selectPreset(selectedPresetId, true);
    } catch (err) {
      composerHint.textContent = "Gagal terhubung ke server lokal: " + err.message;
    }
    await pollTelemetry();
    window.setInterval(pollTelemetry, 2000);
  }

  init();
})();
