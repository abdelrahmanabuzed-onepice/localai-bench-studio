(() => {
  const state = {
    probedEndpoints: [],
    selectedTargets: [],
    prompts: [],
    currentRun: null,
    nextPromptSeq: 1,
  };

  const els = {
    sysOs: document.getElementById("sys-os"),
    sysCpu: document.getElementById("sys-cpu"),
    sysRam: document.getElementById("sys-ram"),
    sysRamPill: document.getElementById("sys-ram-pill"),
    btnProbeAll: document.getElementById("btn-probe-all"),
    endpointsList: document.getElementById("endpoints-list"),
    selectedCount: document.getElementById("selected-count"),
    selectedTargets: document.getElementById("selected-targets"),
    addEndpointForm: document.getElementById("add-endpoint-form"),
    epName: document.getElementById("ep-name"),
    epProvider: document.getElementById("ep-provider"),
    epUrl: document.getElementById("ep-url"),
    manualProvider: document.getElementById("manual-provider"),
    manualUrl: document.getElementById("manual-url"),
    manualModel: document.getElementById("manual-model"),
    btnAddManual: document.getElementById("btn-add-manual"),
    promptsContainer: document.getElementById("prompts-container"),
    btnAddPrompt: document.getElementById("btn-add-prompt"),
    btnRunBench: document.getElementById("btn-run-bench"),
    runTitle: document.getElementById("run-title"),
    runTemp: document.getElementById("run-temp"),
    runMaxTokens: document.getElementById("run-max-tokens"),
    benchStatus: document.getElementById("bench-status"),
    summarySection: document.getElementById("summary-section"),
    matrixSection: document.getElementById("matrix-section"),
    btnExportMd: document.getElementById("btn-export-md"),
    btnExportJson: document.getElementById("btn-export-json"),
    btnExportCsv: document.getElementById("btn-export-csv"),
    historyList: document.getElementById("history-list"),
    btnRefreshHistory: document.getElementById("btn-refresh-history"),
  };

  async function api(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!resp.ok) {
      const err = await resp.text();
      throw new Error(err || `HTTP ${resp.status}`);
    }
    return resp.json();
  }

  function normalizeBaseUrl(url) {
    return String(url || "").trim().replace(/\/+$/, "");
  }

  function targetKey(t) {
    return `${t.provider}::${normalizeBaseUrl(t.base_url)}::${t.model}`;
  }

  function toggleTarget(target) {
    const key = targetKey(target);
    const idx = state.selectedTargets.findIndex((t) => targetKey(t) === key);
    if (idx >= 0) {
      state.selectedTargets.splice(idx, 1);
    } else {
      state.selectedTargets.push(target);
    }
    renderSelectedTargets();
    renderEndpoints();
  }

  function addTarget(target) {
    const key = targetKey(target);
    if (!state.selectedTargets.some((t) => targetKey(t) === key)) {
      state.selectedTargets.push(target);
      renderSelectedTargets();
      renderEndpoints();
    }
  }

  function renderSelectedTargets() {
    els.selectedCount.textContent = `${state.selectedTargets.length} target${state.selectedTargets.length === 1 ? "" : "s"} selected`;
    els.selectedTargets.innerHTML = "";
    state.selectedTargets.forEach((t, idx) => {
      const tag = document.createElement("span");
      tag.className = "target-tag";
      const label = document.createElement("span");
      label.textContent = `${t.provider}: ${t.model}`;
      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.textContent = "×";
      removeBtn.addEventListener("click", () => {
        state.selectedTargets.splice(idx, 1);
        renderSelectedTargets();
        renderEndpoints();
      });
      tag.appendChild(label);
      tag.appendChild(removeBtn);
      els.selectedTargets.appendChild(tag);
    });
  }

  function renderEndpoints() {
    els.endpointsList.innerHTML = "";
    if (!state.probedEndpoints.length) {
      const p = document.createElement("p");
      p.className = "muted";
      p.textContent = "No endpoints configured.";
      els.endpointsList.appendChild(p);
      return;
    }

    state.probedEndpoints.forEach((ep) => {
      const card = document.createElement("div");
      card.className = "endpoint-card";

      const top = document.createElement("div");
      top.className = "endpoint-top";

      const title = document.createElement("strong");
      title.textContent = `${ep.name} (${ep.provider})`;

      const statusWrap = document.createElement("div");
      statusWrap.className = "run-controls";

      const status = document.createElement("span");
      status.className = `status-dot ${ep.online ? "status-online" : "status-offline"}`;
      status.textContent = ep.online ? `ONLINE ${ep.latency_ms}ms` : "OFFLINE";
      statusWrap.appendChild(status);

      if (ep.id !== null && ep.id !== undefined) {
        const delEp = document.createElement("button");
        delEp.type = "button";
        delEp.className = "btn btn-ghost";
        delEp.textContent = "Del";
        delEp.addEventListener("click", async () => {
          try {
            await api(`/api/endpoints/${ep.id}`, { method: "DELETE" });
            const epBase = normalizeBaseUrl(ep.base_url);
            state.selectedTargets = state.selectedTargets.filter(
              (t) => !(t.provider === ep.provider && normalizeBaseUrl(t.base_url) === epBase)
            );
            renderSelectedTargets();
            await probeAll();
          } catch (err) {
            els.benchStatus.textContent = `Failed to delete endpoint: ${err.message}`;
          }
        });
        statusWrap.appendChild(delEp);
      }

      top.appendChild(title);
      top.appendChild(statusWrap);
      card.appendChild(top);

      const meta = document.createElement("div");
      meta.className = "endpoint-meta";
      meta.textContent = ep.online
        ? `${ep.base_url} • ${ep.models.length} model(s)`
        : `${ep.base_url} • ${ep.error || "unreachable"}`;
      card.appendChild(meta);

      if (ep.online && ep.models.length) {
        const chips = document.createElement("div");
        chips.className = "model-chips";
        ep.models.forEach((m) => {
          const target = { provider: ep.provider, base_url: ep.base_url, model: m.name };
          const active = state.selectedTargets.some((s) => targetKey(s) === targetKey(target));
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = `model-chip ${active ? "active" : ""}`;
          btn.textContent = m.parameter_size ? `${m.name} (${m.parameter_size})` : m.name;
          btn.addEventListener("click", () => toggleTarget(target));
          chips.appendChild(btn);
        });
        card.appendChild(chips);
      }

      els.endpointsList.appendChild(card);
    });
  }

  function renderPrompts() {
    els.promptsContainer.innerHTML = "";
    state.prompts.forEach((p, idx) => {
      const box = document.createElement("div");
      box.className = "prompt-item";

      const head = document.createElement("div");
      head.className = "prompt-item-head";

      const labelInput = document.createElement("input");
      labelInput.type = "text";
      labelInput.value = p.label;
      labelInput.placeholder = `Prompt ${idx + 1} label`;
      labelInput.addEventListener("input", (e) => {
        p.label = e.target.value;
      });

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "btn btn-ghost";
      removeBtn.textContent = "Remove";
      removeBtn.disabled = state.prompts.length <= 1;
      removeBtn.addEventListener("click", () => {
        state.prompts.splice(idx, 1);
        renderPrompts();
      });

      head.appendChild(labelInput);
      head.appendChild(removeBtn);

      const textArea = document.createElement("textarea");
      textArea.value = p.text;
      textArea.placeholder = "Enter prompt to benchmark...";
      textArea.addEventListener("input", (e) => {
        p.text = e.target.value;
      });

      box.appendChild(head);
      box.appendChild(textArea);
      els.promptsContainer.appendChild(box);
    });
  }

  function renderRun(run) {
    state.currentRun = run;
    const hasRunId = run && run.id !== null && run.id !== undefined;
    els.btnExportMd.disabled = !hasRunId;
    els.btnExportJson.disabled = !hasRunId;
    els.btnExportCsv.disabled = !hasRunId;

    const comparison = (run && run.comparison) || { model_summary: [], prompts: [] };
    const summary = comparison.model_summary || [];
    const maxTps = Math.max(1, ...summary.map((s) => Number(s.avg_tokens_per_sec) || 0));

    els.summarySection.innerHTML = "";
    if (!summary.length) {
      const p = document.createElement("p");
      p.className = "muted";
      p.textContent = "No model results in this run.";
      els.summarySection.appendChild(p);
    } else {
      const table = document.createElement("table");
      table.className = "summary-table";
      const thead = document.createElement("thead");
      thead.innerHTML = `
        <tr>
          <th>Model</th>
          <th>Provider</th>
          <th>Avg TTFT</th>
          <th>Avg Total</th>
          <th>Tokens/s</th>
          <th>Chars/s</th>
          <th>OK</th>
        </tr>
      `;
      table.appendChild(thead);

      const tbody = document.createElement("tbody");
      summary.forEach((row) => {
        const tr = document.createElement("tr");
        const pct = Math.min(100, Math.round(((Number(row.avg_tokens_per_sec) || 0) / maxTps) * 100));

        const tdModel = document.createElement("td");
        tdModel.textContent = row.model;

        const tdProv = document.createElement("td");
        tdProv.textContent = row.provider;

        const tdTtft = document.createElement("td");
        tdTtft.textContent = row.avg_ttft_ms !== null ? `${row.avg_ttft_ms} ms` : "-";

        const tdTotal = document.createElement("td");
        tdTotal.textContent = row.avg_total_ms !== null ? `${row.avg_total_ms} ms` : "-";

        const tdTps = document.createElement("td");
        const tpsVal = document.createElement("div");
        tpsVal.textContent = `${row.avg_tokens_per_sec} tok/s`;
        const track = document.createElement("div");
        track.className = "bar-track";
        const fill = document.createElement("div");
        fill.className = "bar-fill";
        fill.style.width = `${pct}%`;
        track.appendChild(fill);
        tdTps.appendChild(tpsVal);
        tdTps.appendChild(track);

        const tdCps = document.createElement("td");
        tdCps.textContent = `${row.avg_chars_per_sec}`;

        const tdOk = document.createElement("td");
        tdOk.textContent = `${row.ok_count}/${row.runs}`;

        tr.append(tdModel, tdProv, tdTtft, tdTotal, tdTps, tdCps, tdOk);
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      els.summarySection.appendChild(table);
    }

    els.matrixSection.innerHTML = "";
    (comparison.prompts || []).forEach((p) => {
      const block = document.createElement("div");
      block.className = "matrix-prompt-block";

      const header = document.createElement("div");
      header.className = "endpoint-top";

      const h3 = document.createElement("strong");
      h3.textContent = p.prompt_label || p.prompt_id;
      header.appendChild(h3);

      if (p.fastest_tps_model) {
        const badge = document.createElement("span");
        badge.className = "badge-gold";
        badge.textContent = `Fastest: ${p.fastest_tps_model}`;
        header.appendChild(badge);
      }

      const promptBody = document.createElement("p");
      promptBody.className = "muted";
      promptBody.textContent = p.prompt_text;

      const grid = document.createElement("div");
      grid.className = "matrix-grid";

      (p.entries || []).forEach((entry) => {
        const cell = document.createElement("div");
        const entryKey = `${entry.provider}::${entry.model}::${entry.endpoint_url}`;
        const isWinner =
          entry.status === "ok" &&
          (p.fastest_tps_key
            ? entryKey === p.fastest_tps_key
            : Boolean(p.fastest_tps_model && entry.model === p.fastest_tps_model));
        cell.className = `matrix-cell ${isWinner ? "winner" : ""}`;

        const cellHead = document.createElement("div");
        cellHead.className = "endpoint-top";
        const modelName = document.createElement("strong");
        modelName.textContent = `${entry.model} (${entry.provider})`;
        const stat = document.createElement("span");
        stat.className = `status-dot ${entry.status === "ok" ? "status-online" : "status-offline"}`;
        stat.textContent = entry.status === "ok" ? `${entry.tokens_per_sec} tok/s` : "ERROR";
        cellHead.append(modelName, stat);

        const metrics = document.createElement("div");
        metrics.className = "matrix-metrics";
        metrics.textContent = `TTFT: ${entry.ttft_ms ?? "-"} ms • Total: ${entry.total_ms} ms • Tokens: ${entry.tokens_out} (${entry.token_source})`;

        const pre = document.createElement("pre");
        pre.className = "output-pre";
        pre.textContent = entry.status === "ok" ? entry.output_text || "(empty response)" : entry.error || "Error";

        cell.append(cellHead, metrics, pre);
        grid.appendChild(cell);
      });

      block.append(header, promptBody, grid);
      els.matrixSection.appendChild(block);
    });
  }

  async function loadSystem() {
    try {
      const s = await api("/api/system");
      els.sysOs.textContent = `${s.os} (Py ${s.python_version})`;
      els.sysCpu.textContent = s.cpu_percent !== null ? `${s.cpu_percent}% (${s.cpu_count_logical}c)` : `${s.cpu_count_logical || "?"}c`;
      els.sysRam.textContent = s.ram_total_gb !== null ? `${s.ram_used_gb}/${s.ram_total_gb} GB` : "n/a";
      if (els.sysRamPill) {
        els.sysRamPill.classList.remove("pill-warn", "pill-critical");
        if (s.headroom_level === "warn") {
          els.sysRamPill.classList.add("pill-warn");
        } else if (s.headroom_level === "critical") {
          els.sysRamPill.classList.add("pill-critical");
        }
      }
    } catch (_) {
      els.sysOs.textContent = "unavailable";
    }
  }

  async function probeAll() {
    els.btnProbeAll.disabled = true;
    els.btnProbeAll.textContent = "Probing...";
    try {
      const res = await api("/api/probe", { method: "POST", body: JSON.stringify({}) });
      state.probedEndpoints = res.endpoints || [];
      renderEndpoints();
    } catch (err) {
      els.benchStatus.textContent = `Probe failed: ${err.message}`;
    } finally {
      els.btnProbeAll.disabled = false;
      els.btnProbeAll.textContent = "Probe Endpoints";
    }
  }

  async function loadHistory() {
    const res = await api("/api/runs?limit=20");
    const runs = res.runs || [];
    els.historyList.innerHTML = "";
    if (!runs.length) {
      const p = document.createElement("p");
      p.className = "muted";
      p.textContent = "No saved benchmark runs yet.";
      els.historyList.appendChild(p);
      return;
    }

    runs.forEach((r) => {
      const row = document.createElement("div");
      row.className = "history-item";

      const info = document.createElement("div");
      info.className = "history-info";
      const t = document.createElement("div");
      t.className = "history-title";
      t.textContent = `#${r.id} — ${r.title}`;
      const sub = document.createElement("div");
      sub.className = "history-sub";
      sub.textContent = `${r.ok_count || 0}/${r.result_count || 0} ok • avg ${r.avg_tps ?? 0} tok/s`;
      info.append(t, sub);
      info.addEventListener("click", async () => {
        try {
          const full = await api(`/api/runs/${r.id}`);
          renderRun(full);
          els.benchStatus.textContent = `Loaded run #${r.id} (${(full.results || []).length} result(s)).`;
        } catch (err) {
          els.benchStatus.textContent = `Failed to load run #${r.id}: ${err.message}`;
        }
      });

      const del = document.createElement("button");
      del.type = "button";
      del.className = "btn btn-ghost";
      del.textContent = "Del";
      del.addEventListener("click", async () => {
        try {
          await api(`/api/runs/${r.id}`, { method: "DELETE" });
          if (state.currentRun && state.currentRun.id === r.id) {
            state.currentRun = null;
            els.btnExportMd.disabled = true;
            els.btnExportJson.disabled = true;
            els.btnExportCsv.disabled = true;
            els.summarySection.innerHTML = '<p class="muted">Run deleted. Select another run or execute a new benchmark.</p>';
            els.matrixSection.innerHTML = "";
          }
          els.benchStatus.textContent = `Deleted run #${r.id}.`;
          await loadHistory();
        } catch (err) {
          els.benchStatus.textContent = `Failed to delete run #${r.id}: ${err.message}`;
        }
      });

      row.append(info, del);
      els.historyList.appendChild(row);
    });
  }

  async function init() {
    const defaults = await api("/api/defaults");
    state.prompts = (defaults.prompts || []).map((p) => ({ ...p }));
    state.nextPromptSeq = state.prompts.length + 1;
    renderPrompts();
    renderSelectedTargets();
    await Promise.all([loadSystem(), probeAll(), loadHistory()]);
  }

  els.btnProbeAll.addEventListener("click", probeAll);
  els.btnRefreshHistory.addEventListener("click", () => {
    loadHistory().catch((err) => {
      els.benchStatus.textContent = `History refresh failed: ${err.message}`;
    });
  });

  els.addEndpointForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await api("/api/endpoints", {
        method: "POST",
        body: JSON.stringify({
          name: els.epName.value.trim(),
          provider: els.epProvider.value,
          base_url: els.epUrl.value.trim(),
        }),
      });
      els.epName.value = "";
      els.epUrl.value = "";
      els.benchStatus.textContent = "Endpoint saved.";
      await probeAll();
    } catch (err) {
      els.benchStatus.textContent = `Could not save endpoint: ${err.message}`;
    }
  });

  els.btnAddManual.addEventListener("click", () => {
    const model = els.manualModel.value.trim();
    const base_url = normalizeBaseUrl(els.manualUrl.value);
    if (!model || !base_url) return;
    addTarget({ provider: els.manualProvider.value, base_url, model });
    els.manualModel.value = "";
  });

  els.btnAddPrompt.addEventListener("click", () => {
    const n = state.nextPromptSeq++;
    state.prompts.push({ id: `prompt_${n}`, label: `Prompt ${n}`, text: "" });
    renderPrompts();
  });

  els.btnRunBench.addEventListener("click", async () => {
    if (!state.selectedTargets.length) {
      els.benchStatus.textContent = "Select at least one model target before running.";
      return;
    }
    const validPrompts = state.prompts.filter((p) => p.text.trim().length > 0);
    if (!validPrompts.length) {
      els.benchStatus.textContent = "Enter at least one non-empty prompt.";
      return;
    }

    const parsedTemp = parseFloat(els.runTemp.value);
    const parsedMax = parseInt(els.runMaxTokens.value, 10);

    els.btnRunBench.disabled = true;
    els.benchStatus.textContent = "Running benchmark across selected models...";
    try {
      const payload = {
        title: els.runTitle.value.trim() || "Benchmark Run",
        targets: state.selectedTargets,
        prompts: validPrompts,
        temperature: Number.isFinite(parsedTemp) ? parsedTemp : 0.2,
        max_tokens: Number.isFinite(parsedMax) && parsedMax > 0 ? parsedMax : 256,
      };
      const run = await api("/api/benchmark", { method: "POST", body: JSON.stringify(payload) });
      renderRun(run);
      await loadHistory();
      els.benchStatus.textContent = `Completed run #${run.id} (${run.results.length} result(s)).`;
    } catch (err) {
      els.benchStatus.textContent = `Benchmark failed: ${err.message}`;
    } finally {
      els.btnRunBench.disabled = false;
    }
  });

  els.btnExportMd.addEventListener("click", () => {
    if (state.currentRun && state.currentRun.id != null) {
      window.location.href = `/api/runs/${state.currentRun.id}/export?format=markdown&download=true`;
    }
  });

  els.btnExportJson.addEventListener("click", () => {
    if (state.currentRun && state.currentRun.id != null) {
      window.location.href = `/api/runs/${state.currentRun.id}/export?format=json&download=true`;
    }
  });

  els.btnExportCsv.addEventListener("click", () => {
    if (state.currentRun && state.currentRun.id != null) {
      window.location.href = `/api/runs/${state.currentRun.id}/export?format=csv&download=true&bom=true`;
    }
  });

  init().catch((err) => {
    els.benchStatus.textContent = `Initialization error: ${err.message}`;
  });
})();
