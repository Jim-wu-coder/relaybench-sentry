(() => {
  const state = {
    data: null,
    split: "overall",
    selectedTaskId: null,
    selectedGen: "v1",
    selectedSpanIdx: 0,
    playIndex: 0,
    playing: false,
    timer: null,
  };

  const els = {
    meta: document.getElementById("dataset-meta"),
    scoreboard: document.getElementById("scoreboard-grid"),
    taskSelect: document.getElementById("task-select"),
    taskBanner: document.getElementById("task-banner"),
    relayBadge: document.getElementById("relay-status-badge"),
    relayGraph: document.getElementById("relay-graph"),
    scrubber: document.getElementById("scrubber"),
    scrubberLabel: document.getElementById("scrubber-label"),
    tokenChart: document.getElementById("token-chart"),
    convIdDisplay: document.getElementById("conv-id-display"),
    waterfall: document.getElementById("waterfall"),
    spanInspector: document.getElementById("span-inspector"),
    seatSummary: document.getElementById("seat-summary-box"),
    ledgerBody: document.querySelector("#ledger-table tbody"),
    ledgerGenFilter: document.getElementById("ledger-gen-filter"),
    ledgerSplitFilter: document.getElementById("ledger-split-filter"),
    btnCopyTrace: document.getElementById("btn-copy-trace"),
  };

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(n) {
    return Number(n || 0).toLocaleString("en-US");
  }

  function pct(r) {
    return `${(Number(r || 0) * 100).toFixed(1)}%`;
  }

  function isSilentLength(sp) {
    return sp.error_kind === "silent_length_truncation" ||
      (sp.op === "gen_ai.chat" && sp.finish_reason === "length" && Number(sp.reasoning_tokens || 0) >= Number(sp.output_tokens || 0) && Number(sp.output_tokens || 0) > 0);
  }

  function countSilentLength(run) {
    if (!run) return 0;
    if (typeof run.silent_truncations === "number") return run.silent_truncations;
    return (run.spans || []).filter(isSilentLength).length;
  }

  function getActiveRun() {
    if (!state.data || !state.selectedTaskId) return null;
    return (state.data.runs?.[state.selectedGen] || {})[state.selectedTaskId] || null;
  }

  function computeSplitSilentCount(gen, splitKey) {
    const runsByTask = state.data?.runs?.[gen] || {};
    let total = 0;
    for (const run of Object.values(runsByTask)) {
      if (splitKey === "overall" || run.split === splitKey) {
        total += countSilentLength(run);
      }
    }
    return total;
  }

  function renderScoreboard() {
    const summaries = state.data?.summaries || {};
    const gens = ["v1", "v2", "v3"].filter((g) => summaries[g]);
    const labels = {
      v1: "v1 · Naive Uniform Baseline",
      v2: "v2 · Trace-Driven Harness Fix",
      v3: "v3 · Heterogeneous Open-Weight",
    };

    els.scoreboard.innerHTML = gens.map((g) => {
      const s = summaries[g];
      const block = s?.[state.split] || s?.overall || {};
      const silentLen = typeof block.silent_truncations === "number" ? block.silent_truncations : computeSplitSilentCount(g, state.split);
      const isActive = g === state.selectedGen;
      const hidBadge = `${block.hidden_passed ?? 0}/${block.count ?? 0} (${pct(block.hidden_rate)})`;
      return `
        <div class="gen-card ${isActive ? "highlight" : ""}">
          <div class="gen-card-head">
            <span class="gen-title">${esc(labels[g] || g)}</span>
            <span class="badge ${(block.hidden_rate || 0) >= 0.6 ? "pass" : (block.hidden_rate || 0) > 0 ? "warn" : "fail"}">
              Hidden ${esc(hidBadge)}
            </span>
          </div>
          <div class="kpi-grid">
            <div class="kpi"><span class="kpi-label">Visible Smoke Pass</span><div class="kpi-val">${block.visible_passed ?? 0}/${block.count ?? 0} (${pct(block.visible_rate)})</div></div>
            <div class="kpi"><span class="kpi-label">Total Tokens</span><div class="kpi-val">${fmtNum(block.total_tokens)}</div></div>
            <div class="kpi"><span class="kpi-label">Silent CoT Truncations</span><div class="kpi-val" style="color:${silentLen > 0 ? "var(--warn)" : "var(--pass)"}">${fmtNum(silentLen)}</div></div>
            <div class="kpi"><span class="kpi-label">Broken Tool Calls</span><div class="kpi-val" style="color:${(block.broken_tool_calls || 0) > 0 ? "var(--err)" : "var(--pass)"}">${fmtNum(block.broken_tool_calls)}</div></div>
            <div class="kpi"><span class="kpi-label">Cost (USD Credits)</span><div class="kpi-val">$${Number(block.cost_usd || 0).toFixed(4)}</div></div>
            <div class="kpi"><span class="kpi-label">Cache Hit / p50 Latency</span><div class="kpi-val">${pct(block.cache_hit_rate)} · ${Number(block.p50_latency_s || 0).toFixed(1)}s</div></div>
          </div>
        </div>
      `;
    }).join("");
  }

  function populateTaskSelect() {
    const catalog = state.data?.task_catalog || [];
    els.taskSelect.innerHTML = catalog.map((t) => {
      const r1 = state.data?.runs?.v1?.[t.task_id];
      const r2 = state.data?.runs?.v2?.[t.task_id];
      const r3 = state.data?.runs?.v3?.[t.task_id];
      const statusStr = ["v1", "v2", "v3"]
        .filter((g) => state.data?.runs?.[g]?.[t.task_id])
        .map((g) => {
          const r = state.data.runs[g][t.task_id];
          return `${g}:${r.hidden_passed ? "✓" : "✗"}`;
        })
        .join(" ");
      return `<option value="${esc(t.task_id)}">[${esc(t.split.toUpperCase())}] ${esc(t.task_id)} — ${esc(t.title)} (${esc(statusStr)})</option>`;
    }).join("");

    if (!state.selectedTaskId && catalog.length) {
      state.selectedTaskId = catalog[0].task_id;
    }
    if (state.selectedTaskId) {
      els.taskSelect.value = state.selectedTaskId;
    }
  }

  function renderTaskBanner(run) {
    if (!run) {
      els.taskBanner.innerHTML = `<span class="muted">No recorded telemetry for ${esc(state.selectedGen)} / ${esc(state.selectedTaskId)}.</span>`;
      return;
    }
    const silentLen = countSilentLength(run);
    els.taskBanner.innerHTML = `
      <div>
        <strong>${esc(run.task_id)}</strong>
        <span class="badge info">${esc(run.split.toUpperCase())}</span>
        <span class="badge ${run.visible_passed ? "pass" : "fail"}">Visible: ${run.visible_passed ? "PASS" : "FAIL"}</span>
        <span class="badge ${run.hidden_passed ? "pass" : "fail"}">Hidden: ${run.hidden_passed ? "PASS" : "FAIL"}</span>
        ${silentLen > 0 ? `<span class="badge warn">Silent Length Cuts: ${silentLen}</span>` : ""}
      </div>
      <div class="mono small muted">
        Rounds: ${run.rounds_used} · Verifier: ${esc(run.verifier_verdict)} · Tokens: ${fmtNum(run.total_tokens)} · Cost: $${Number(run.cost_usd || 0).toFixed(5)} · ${Number(run.latency_s || 0).toFixed(1)}s
      </div>
    `;
  }

  function renderRelayGraph(run, activeSpan) {
    if (!run) {
      els.relayGraph.innerHTML = "";
      els.relayBadge.textContent = "—";
      return;
    }
    const seats = run.seats || [];
    els.relayBadge.className = `badge ${run.hidden_passed ? "pass" : "fail"}`;
    els.relayBadge.textContent = run.hidden_passed ? "VERIFIED PASS" : "FAILED HIDDEN SUITE";

    els.relayGraph.innerHTML = seats.map((s, idx) => {
      const isCurrent = activeSpan && activeSpan.seat === s.seat && Number(activeSpan.round) === Number(s.round);
      const seatSpans = (run.spans || []).filter((sp) => sp.seat === s.seat && Number(sp.round) === Number(s.round));
      const hasErr = seatSpans.some((sp) => sp.status === "error" || isSilentLength(sp));
      const arrow = idx < seats.length - 1 ? `<span class="relay-arrow">→</span>` : "";
      return `
        <div class="seat-node ${isCurrent ? "active" : ""} ${hasErr ? "has-err" : ""}">
          <div class="seat-name">${esc(s.seat)} <span class="small muted">R${s.round}</span></div>
          <div class="seat-meta mono">${esc((s.model || "").split("/").pop())}</div>
          <div class="seat-meta">Tok: ${fmtNum((s.input_tokens || 0) + (s.output_tokens || 0))} · Err: ${s.broken_tool_calls || 0}</div>
        </div>
        ${arrow}
      `;
    }).join("");
  }

  function renderTokenChart(run, activeIdx) {
    const spans = (run?.spans || []).filter((sp) => sp.op === "gen_ai.chat");
    if (!spans.length) {
      els.tokenChart.innerHTML = `<p class="muted small">No gen_ai.chat spans in this run.</p>`;
      return;
    }
    const W = 720;
    const H = 175;
    const padL = 52;
    const padR = 16;
    const padT = 14;
    const padB = 26;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    let cumIn = 0;
    let cumOut = 0;
    let cumReason = 0;
    const pts = spans.map((sp, i) => {
      cumIn += Number(sp.input_tokens || 0);
      cumOut += Number(sp.output_tokens || 0);
      cumReason += Number(sp.reasoning_tokens || 0);
      return {
        i,
        total: cumIn + cumOut,
        out: cumOut,
        reason: cumReason,
        silent: isSilentLength(sp),
        spanRef: sp,
      };
    });

    const maxY = Math.max(100, pts[pts.length - 1].total);
    const xAt = (idx) => padL + (spans.length === 1 ? plotW / 2 : (idx / (spans.length - 1)) * plotW);
    const yAt = (val) => padT + plotH - (val / maxY) * plotH;

    const totalLine = pts.map((p) => `${xAt(p.i).toFixed(1)},${yAt(p.total).toFixed(1)}`).join(" ");
    const reasonLine = pts.map((p) => `${xAt(p.i).toFixed(1)},${yAt(p.reason).toFixed(1)}`).join(" ");

    const activeAllSpan = (run?.spans || [])[activeIdx];
    const markers = pts.map((p) => {
      const cx = xAt(p.i).toFixed(1);
      const cy = yAt(p.total).toFixed(1);
      const isActive = activeAllSpan && activeAllSpan.span_id === p.spanRef.span_id;
      const fill = p.silent ? "#fbbf24" : isActive ? "#ffffff" : "#8e6cf5";
      const r = isActive ? 5.5 : p.silent ? 4.5 : 3.2;
      return `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}" stroke="#0b0f17" stroke-width="1.5" />`;
    }).join("");

    els.tokenChart.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#28324a" />
        <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#28324a" />
        <text x="6" y="${padT + 10}" fill="#93a3c0" font-size="11">${fmtNum(maxY)}</text>
        <text x="6" y="${H - padB}" fill="#93a3c0" font-size="11">0</text>
        <text x="${padL}" y="${H - 6}" fill="#93a3c0" font-size="11">Chat #1</text>
        <text x="${W - padR - 58}" y="${H - 6}" fill="#93a3c0" font-size="11">Chat #${spans.length}</text>
        <polyline fill="none" stroke="#8e6cf5" stroke-width="2.5" points="${totalLine}" />
        <polyline fill="none" stroke="#fbbf24" stroke-width="2" stroke-dasharray="4 3" points="${reasonLine}" />
        ${markers}
      </svg>
    `;
  }

  function renderWaterfall(run) {
    const spans = run?.spans || [];
    if (!spans.length) {
      els.waterfall.innerHTML = `<p class="muted small">No spans available.</p>`;
      els.convIdDisplay.textContent = "conversation_id: —";
      return;
    }
    els.convIdDisplay.textContent = `conversation_id: ${run.conversation_id}`;
    const maxEnd = Math.max(10, ...spans.map((s) => Number(s.start_ms || 0) + Number(s.duration_ms || 0)));

    els.waterfall.innerHTML = spans.map((sp, idx) => {
      const isRoot = sp.op === "gen_ai.invoke_agent";
      const leftPct = Math.min(98, (Number(sp.start_ms || 0) / maxEnd) * 100);
      const widthPct = Math.max(1.5, Math.min(100 - leftPct, (Number(sp.duration_ms || 1) / maxEnd) * 100));
      const silent = isSilentLength(sp);
      const isErr = sp.status === "error" || silent;
      const color = isErr ? "var(--err)" : sp.duplicate_blocked ? "var(--pass)" : sp.op === "gen_ai.chat" ? "var(--accent)" : sp.op === "gen_ai.handoff" ? "var(--info)" : "#38bdf8";
      const tag = silent ? " [LEN-BLACKHOLE]" : isErr ? ` [${sp.error_kind || "ERR"}]` : sp.duplicate_blocked ? " [DEDUP-SAVED]" : "";

      return `
        <div class="span-row ${isRoot ? "" : "child"} ${idx === state.selectedSpanIdx ? "selected" : ""} ${isErr ? "error" : sp.duplicate_blocked ? "dup" : ""}" data-span-idx="${idx}">
          <div class="span-title mono" title="${esc(sp.name + tag)}">${esc(sp.seat)} · ${esc(sp.name)}${esc(tag)}</div>
          <div class="bar-track"><div class="bar-fill" style="left:${leftPct.toFixed(2)}%;width:${widthPct.toFixed(2)}%;background:${color};"></div></div>
          <div class="mono small muted">${Number(sp.duration_ms || 0).toFixed(0)} ms</div>
          <div class="mono small muted">${sp.op === "gen_ai.chat" ? `${fmtNum((sp.input_tokens || 0) + (sp.output_tokens || 0))}t` : sp.handoff_chars ? `${sp.handoff_chars}c` : sp.status}</div>
        </div>
      `;
    }).join("");

    els.waterfall.querySelectorAll(".span-row").forEach((el) => {
      el.addEventListener("click", () => {
        state.selectedSpanIdx = Number(el.dataset.spanIdx);
        state.playIndex = state.selectedSpanIdx;
        pausePlayback();
        renderReplayView();
      });
    });
  }

  function renderInspector(run) {
    const spans = run?.spans || [];
    const sp = spans[state.selectedSpanIdx];
    if (!run || !sp) {
      els.spanInspector.innerHTML = `<p class="muted">Select a span to inspect details.</p>`;
      els.seatSummary.innerHTML = "";
      return;
    }
    const silent = isSilentLength(sp);
    els.spanInspector.innerHTML = `
      <table class="kv-table">
        <tr><th>Sentry Op</th><td class="mono">${esc(sp.op)}</td></tr>
        <tr><th>Trace ID</th><td class="mono small">${esc(sp.trace_id)}</td></tr>
        <tr><th>Conversation ID</th><td class="mono small">${esc(sp.conversation_id)}</td></tr>
        <tr><th>Seat / Round</th><td>${esc(sp.seat)} (Round ${sp.round})</td></tr>
        <tr><th>Status</th><td><span class="badge ${sp.status === "error" || silent ? "fail" : "pass"}">${silent ? "silent_length_truncation" : esc(sp.status)}</span></td></tr>
        ${sp.model ? `<tr><th>Model</th><td class="mono">${esc(sp.model)}</td></tr>` : ""}
        ${sp.op === "gen_ai.chat" ? `
          <tr><th>Tokens (In / Cached)</th><td class="mono">${fmtNum(sp.input_tokens)} / ${fmtNum(sp.cached_tokens)}</td></tr>
          <tr><th>Tokens (Out / Reasoning)</th><td class="mono">${fmtNum(sp.output_tokens)} / ${fmtNum(sp.reasoning_tokens)}</td></tr>
          <tr><th>Finish Reason</th><td class="mono">${esc(sp.finish_reason)}</td></tr>
        ` : ""}
        ${sp.tool_name ? `<tr><th>Tool</th><td class="mono">${esc(sp.tool_name)} (${esc(sp.error_kind || "ok")})</td></tr>` : ""}
        ${sp.handoff_to ? `<tr><th>Handoff</th><td class="mono">${esc(sp.handoff_from)} → ${esc(sp.handoff_to)} (${fmtNum(sp.handoff_chars)} chars)</td></tr>` : ""}
        <tr><th>Duration / Cost</th><td class="mono">${Number(sp.duration_ms || 0).toFixed(1)} ms · $${Number(sp.cost_usd || 0).toFixed(6)}</td></tr>
      </table>
      ${sp.tool_args_preview ? `<div class="small muted">Arguments</div><pre class="code-preview mono">${esc(sp.tool_args_preview)}</pre>` : ""}
      ${sp.tool_result_preview ? `<div class="small muted">Output / Handoff Payload</div><pre class="code-preview mono">${esc(sp.tool_result_preview)}</pre>` : ""}
    `;

    const matchingSeat = (run.seats || []).find((s) => s.seat === sp.seat && Number(s.round) === Number(sp.round));
    els.seatSummary.innerHTML = matchingSeat
      ? `<div class="small muted" style="margin-top:10px;">Seat Final Output (${esc(matchingSeat.seat)} R${matchingSeat.round})</div><pre class="code-preview">${esc(matchingSeat.final_text)}</pre>`
      : "";
  }

  function renderReplayView() {
    const run = getActiveRun();
    const spans = run?.spans || [];
    if (state.selectedSpanIdx >= spans.length) state.selectedSpanIdx = Math.max(0, spans.length - 1);
    if (state.playIndex >= spans.length) state.playIndex = Math.max(0, spans.length - 1);
    els.scrubber.max = Math.max(0, spans.length - 1);
    els.scrubber.value = state.playIndex;
    els.scrubberLabel.textContent = spans.length ? `${state.playIndex + 1} / ${spans.length}` : "0 / 0";

    const activeSpan = spans[state.selectedSpanIdx] || null;
    renderTaskBanner(run);
    renderRelayGraph(run, activeSpan);
    renderTokenChart(run, state.selectedSpanIdx);
    renderWaterfall(run);
    renderInspector(run);
  }

  function renderLedger() {
    const trials = state.data?.trials || [];
    const gFilter = els.ledgerGenFilter.value;
    const sFilter = els.ledgerSplitFilter.value;
    const rows = trials.filter((r) => (gFilter === "all" || r.generation === gFilter) && (sFilter === "all" || r.split === sFilter));
    els.ledgerBody.innerHTML = rows.map((r) => `
      <tr>
        <td class="mono">${esc(r.generation)}</td>
        <td class="mono">${esc(r.task_id)}</td>
        <td><span class="badge info">${esc(r.split)}</span></td>
        <td><span class="badge ${r.visible_passed === "1" ? "pass" : "fail"}">${r.visible_passed === "1" ? "PASS" : "FAIL"}</span></td>
        <td><span class="badge ${r.hidden_passed === "1" ? "pass" : "fail"}">${r.hidden_passed === "1" ? "PASS" : "FAIL"}</span></td>
        <td class="mono">${esc(r.rounds_used)}</td>
        <td class="mono">${esc(r.total_chat_calls)}</td>
        <td class="mono">${esc(r.total_tool_calls)}</td>
        <td class="mono">${esc(r.broken_tool_calls)}</td>
        <td class="mono">${esc(r.duplicate_tool_calls)}</td>
        <td class="mono">${fmtNum(r.input_tokens)}</td>
        <td class="mono">${fmtNum(r.cached_tokens)}</td>
        <td class="mono">${fmtNum(r.output_tokens)}</td>
        <td class="mono">${Number(r.latency_s || 0).toFixed(1)}s</td>
        <td class="mono">$${Number(r.cost_usd || 0).toFixed(5)}</td>
        <td class="mono small">${esc(r.conversation_id)}</td>
      </tr>
    `).join("");
  }

  function pausePlayback() {
    state.playing = false;
    if (state.timer) {
      clearInterval(state.timer);
      state.timer = null;
    }
  }

  function stepTo(idx) {
    const spans = getActiveRun()?.spans || [];
    if (!spans.length) return;
    const clamped = Math.max(0, Math.min(spans.length - 1, idx));
    state.playIndex = clamped;
    state.selectedSpanIdx = clamped;
    renderReplayView();
  }

  function bindEvents() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      });
    });

    document.querySelectorAll(".pill[data-split]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".pill[data-split]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.split = btn.dataset.split;
        renderScoreboard();
      });
    });

    document.querySelectorAll(".gen-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        pausePlayback();
        document.querySelectorAll(".gen-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.selectedGen = btn.dataset.gen;
        state.selectedSpanIdx = 0;
        state.playIndex = 0;
        renderScoreboard();
        renderReplayView();
      });
    });

    els.taskSelect.addEventListener("change", () => {
      pausePlayback();
      state.selectedTaskId = els.taskSelect.value;
      state.selectedSpanIdx = 0;
      state.playIndex = 0;
      renderReplayView();
    });

    document.getElementById("btn-play").addEventListener("click", () => {
      const spans = getActiveRun()?.spans || [];
      if (!spans.length) return;
      pausePlayback();
      state.playing = true;
      state.timer = setInterval(() => {
        if (state.playIndex >= spans.length - 1) {
          pausePlayback();
          return;
        }
        stepTo(state.playIndex + 1);
      }, 450);
    });

    document.getElementById("btn-pause").addEventListener("click", pausePlayback);
    document.getElementById("btn-prev").addEventListener("click", () => { pausePlayback(); stepTo(state.playIndex - 1); });
    document.getElementById("btn-next").addEventListener("click", () => { pausePlayback(); stepTo(state.playIndex + 1); });
    document.getElementById("btn-reset").addEventListener("click", () => { pausePlayback(); stepTo(0); });
    els.scrubber.addEventListener("input", () => { pausePlayback(); stepTo(Number(els.scrubber.value)); });

    els.ledgerGenFilter.addEventListener("change", renderLedger);
    els.ledgerSplitFilter.addEventListener("change", renderLedger);

    els.btnCopyTrace.addEventListener("click", () => {
      const run = getActiveRun();
      const sp = run?.spans?.[state.selectedSpanIdx];
      if (!run) return;
      const txt = `conversation_id=${run.conversation_id} trace_id=${sp?.trace_id || (run.trace_ids || [])[0] || ""}`;
      navigator.clipboard?.writeText(txt).catch(() => {});
      els.btnCopyTrace.textContent = "Copied!";
      setTimeout(() => { els.btnCopyTrace.textContent = "Copy IDs"; }, 1200);
    });
  }

  async function init() {
    bindEvents();
    try {
      const resp = await fetch("./data/benchmark_runs.json", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.data = await resp.json();
      const gens = Object.keys(state.data.summaries || {});
      if (gens.includes("v3")) state.selectedGen = "v3";
      else if (gens.includes("v2")) state.selectedGen = "v2";
      document.querySelectorAll(".gen-btn").forEach((b) => b.classList.toggle("active", b.dataset.gen === state.selectedGen));
      els.meta.textContent = `Exported ${state.data.generated_at_utc} · ${(state.data.trials || []).length} trials logged`;
      populateTaskSelect();
      renderScoreboard();
      renderReplayView();
      renderLedger();
    } catch (err) {
      els.meta.textContent = `Failed to load benchmark_runs.json: ${err.message}`;
    }
  }

  init();
})();
