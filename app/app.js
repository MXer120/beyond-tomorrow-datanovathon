/* GridPulse AI — Live Interactive Forecaster & Water-Filling Continuous LP Scheduler.
   Runs 100% locally with zero external dependencies or CDN assets. */

(function () {
  "use strict";

  const state = {
    payload: null,
    grid: "DE",
    horizon: "h6",
    days: 7,
    profileId: "ai_cluster",
    totalMwh: 48,
    maxMw: 6.0,
    minMw: 0.5,
    lambda: 0.35,
    beta: 0.25,
    lastSched: [],
  };

  function el(id) {
    return document.getElementById(id);
  }

  /**
   * Exact continuous LP water-filling solver for box-constrained linear cost:
   *   minimize sum_i c[i] * p[i]
   *   s.t.     sum_i p[i] == totalMwh,  minMw <= p[i] <= maxMw
   * Exact global optimum in O(T log T) (< 0.05 ms per 24h day).
   */
  function solveDayLP(costs, totalMwh, maxMw, minMw) {
    const T = costs.length;
    const clampedMin = Math.min(minMw, totalMwh / T);
    const clampedMax = Math.max(maxMw, totalMwh / T);
    const p = new Array(T).fill(clampedMin);
    let rem = totalMwh - clampedMin * T;
    if (rem <= 1e-9) return p;

    const order = costs.map((c, idx) => ({ c, idx })).sort((a, b) => a.c - b.c);
    for (let k = 0; k < order.length && rem > 1e-9; k++) {
      const i = order[k].idx;
      const room = clampedMax - p[i];
      const add = Math.min(room, rem);
      p[i] += add;
      rem -= add;
    }
    return p;
  }

  function computeWindowSchedule(series) {
    const nHours = Math.min(state.days * 24, series.t.length);
    const start = series.t.length - nHours;
    const slice = {
      t: series.t.slice(start),
      actual: series.actual.slice(start),
      q10: series.q10.slice(start),
      q50: series.q50.slice(start),
      q90: series.q90.slice(start),
      persist: series.persist.slice(start),
      curt_p: series.curt_p.slice(start),
      curt_y: series.curt_y.slice(start),
      vre: series.vre.slice(start),
      price: series.price.slice(start),
    };

    const hasPrice = slice.price.filter((v) => v !== null).length > slice.t.length * 0.8;
    const effBeta = hasPrice ? state.beta : 0.0;
    const nDays = Math.floor(slice.t.length / 24);
    const sched = new Array(slice.t.length).fill(state.totalMwh / 24.0);

    let sumUnifCo2 = 0;
    let sumCpCo2 = 0;
    let sumOrcCo2 = 0;
    let sumUnifEur = 0;
    let sumCpEur = 0;

    for (let d = 0; d < nDays; d++) {
      const s = d * 24;
      const q50 = slice.q50.slice(s, s + 24);
      const q90 = slice.q90.slice(s, s + 24);
      const act = slice.actual.slice(s, s + 24);
      const pr = slice.price.slice(s, s + 24).map((v) => (v === null ? 0 : v));

      const cScale = Math.max(q50.reduce((a, b) => a + b, 0) / 24, 50);
      const pScale = hasPrice ? Math.max(pr.reduce((a, b) => a + Math.abs(b), 0) / 24, 30) : 1;

      const cpCosts = q50.map((m, i) => {
        const ciRisk = (1 - state.lambda) * m + state.lambda * q90[i];
        return (1 - effBeta) * (ciRisk / cScale) + effBeta * (pr[i] / pScale);
      });
      const orcCosts = act.map((a, i) => (1 - effBeta) * (a / cScale) + effBeta * (pr[i] / pScale));

      const pCp = solveDayLP(cpCosts, state.totalMwh, state.maxMw, state.minMw);
      const pOrc = solveDayLP(orcCosts, state.totalMwh, state.maxMw, state.minMw);
      const pUnif = state.totalMwh / 24.0;

      for (let i = 0; i < 24; i++) {
        sched[s + i] = pCp[i];
        sumUnifCo2 += pUnif * act[i];
        sumCpCo2 += pCp[i] * act[i];
        sumOrcCo2 += pOrc[i] * act[i];
        if (hasPrice) {
          sumUnifEur += pUnif * pr[i];
          sumCpEur += pCp[i] * pr[i];
        }
      }
    }

    const co2CutPct = 100 * (1 - sumCpCo2 / Math.max(sumUnifCo2, 1e-6));
    const orcCutPct = 100 * (1 - sumOrcCo2 / Math.max(sumUnifCo2, 1e-6));
    const oracleCapture = 100 * (co2CutPct / Math.max(orcCutPct, 1e-6));
    const dailyUnifKg = sumUnifCo2 / Math.max(nDays, 1);
    const dailyCpKg = sumCpCo2 / Math.max(nDays, 1);
    const annualTonnes = ((dailyUnifKg - dailyCpKg) * 365) / 1000;
    const annualEur = hasPrice ? ((sumUnifEur - sumCpEur) / Math.max(nDays, 1)) * 365 : null;
    const costCutPct = hasPrice ? 100 * (1 - sumCpEur / Math.max(sumUnifEur, 1e-6)) : null;

    return {
      slice,
      sched,
      hasPrice,
      co2CutPct,
      oracleCapture,
      dailyUnifKg,
      dailyCpKg,
      annualTonnes,
      annualEur,
      costCutPct,
    };
  }

  function setupCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(300, Math.floor(rect.width * dpr));
    canvas.height = Math.max(160, Math.floor(rect.height * dpr));
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, W: rect.width, H: rect.height };
  }

  function drawMainChart(res) {
    const canvas = el("mainChart");
    const { ctx, W, H } = setupCanvas(canvas);
    const { slice, sched } = res;
    const N = slice.t.length;

    ctx.clearRect(0, 0, W, H);
    const pad = { l: 52, r: 44, t: 18, b: 30 };
    const cw = W - pad.l - pad.r;
    const ch = H - pad.t - pad.b;

    const maxCi = Math.max(...slice.q90, ...slice.actual) * 1.12;
    const maxMw = Math.max(state.maxMw, ...sched, 1) * 1.15;

    const xOf = (i) => pad.l + (i / Math.max(N - 1, 1)) * cw;
    const yCi = (v) => pad.t + ch - (v / Math.max(maxCi, 1)) * ch;
    const yMw = (v) => pad.t + ch - (v / Math.max(maxMw, 1)) * (ch * 0.42);

    // Horizontal gridlines & left Y axis (gCO2/kWh)
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Consolas, monospace";
    ctx.textAlign = "right";
    for (let g = 0; g <= 4; g++) {
      const val = (maxCi * g) / 4;
      const y = yCi(val);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(W - pad.r, y);
      ctx.stroke();
      ctx.fillText(Math.round(val).toString(), pad.l - 8, y + 4);
    }

    // Surplus/curtailment background shading
    const barW = Math.max(2, cw / N);
    for (let i = 0; i < N; i++) {
      if (slice.curt_y[i] === 1) {
        ctx.fillStyle = "rgba(245, 158, 11, 0.11)";
        ctx.fillRect(xOf(i) - barW / 2, pad.t, barW, ch);
      }
    }

    // Optimal scheduled load bars (bottom 42% overlay)
    for (let i = 0; i < N; i++) {
      const yTop = yMw(sched[i]);
      const hBar = pad.t + ch - yTop;
      ctx.fillStyle = "rgba(16, 185, 129, 0.28)";
      ctx.fillRect(xOf(i) - barW * 0.42, yTop, barW * 0.84, hBar);
    }

    // Conformal 80% prediction interval ribbon (q10..q90)
    ctx.beginPath();
    for (let i = 0; i < N; i++) {
      const x = xOf(i), y = yCi(slice.q90[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    for (let i = N - 1; i >= 0; i--) {
      ctx.lineTo(xOf(i), yCi(slice.q10[i]));
    }
    ctx.closePath();
    ctx.fillStyle = "rgba(20, 184, 166, 0.20)";
    ctx.fill();

    // GridPulse-CP median line (dashed teal)
    ctx.beginPath();
    ctx.strokeStyle = "#14b8a6";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([5, 3]);
    for (let i = 0; i < N; i++) {
      const x = xOf(i), y = yCi(slice.q50[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // Actual realized carbon intensity (crisp white line)
    ctx.beginPath();
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 2.0;
    for (let i = 0; i < N; i++) {
      const x = xOf(i), y = yCi(slice.actual[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // X-axis date ticks
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "center";
    const step = Math.max(1, Math.floor(N / 6));
    for (let i = 0; i < N; i += step) {
      ctx.fillText(slice.t[i].slice(5, 13) + "h", xOf(i), H - 10);
    }

    // Right axis unit label
    ctx.save();
    ctx.fillStyle = "#6ee7b7";
    ctx.textAlign = "left";
    ctx.fillText("MW", W - pad.r + 8, pad.t + ch - 4);
    ctx.fillText(state.maxMw.toFixed(1), W - pad.r + 8, yMw(state.maxMw) + 4);
    ctx.restore();

    // Store geometry for hover tooltip
    state._chartGeom = { pad, cw, ch, N, slice, sched, xOf };
  }

  function drawSubChart(res) {
    const canvas = el("subChart");
    const { ctx, W, H } = setupCanvas(canvas);
    const { slice, hasPrice } = res;
    const N = slice.t.length;
    ctx.clearRect(0, 0, W, H);

    const pad = { l: 52, r: 44, t: 16, b: 26 };
    const cw = W - pad.l - pad.r;
    const ch = H - pad.t - pad.b;
    const xOf = (i) => pad.l + (i / Math.max(N - 1, 1)) * cw;

    const vals = hasPrice
      ? slice.price.map((v) => (v === null ? 0 : v))
      : slice.vre;
    const minV = hasPrice ? Math.min(0, ...vals) * 1.08 : 0;
    const maxV = Math.max(...vals, 20) * 1.12;
    const span = Math.max(maxV - minV, 1);
    const yOf = (v) => pad.t + ch - ((v - minV) / span) * ch;

    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Consolas, monospace";
    ctx.textAlign = "right";
    for (let g = 0; g <= 3; g++) {
      const val = minV + (span * g) / 3;
      const y = yOf(val);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(W - pad.r, y);
      ctx.stroke();
      ctx.fillText(Math.round(val).toString(), pad.l - 8, y + 4);
    }

    // Zero line if prices dip negative
    if (hasPrice && minV < 0) {
      ctx.strokeStyle = "rgba(244, 63, 94, 0.55)";
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(pad.l, yOf(0));
      ctx.lineTo(W - pad.r, yOf(0));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Area + line for Price (DE) or VRE Share % (UK)
    ctx.beginPath();
    for (let i = 0; i < N; i++) {
      const x = xOf(i), y = yOf(vals[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = "#3b82f6";
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Surplus probability overlay (0..1 on right axis, amber)
    ctx.beginPath();
    for (let i = 0; i < N; i++) {
      const x = xOf(i);
      const y = pad.t + ch - slice.curt_p[i] * ch;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = "#fcd34d";
    ctx.textAlign = "left";
    ctx.fillText("P=1.0", W - pad.r + 6, pad.t + 8);
    ctx.fillText("P=0.0", W - pad.r + 6, pad.t + ch);

    el("subChartTitle").textContent = hasPrice
      ? "DE-LU Wholesale Price (EUR/MWh) & Surplus Probability"
      : "UK GB Renewable VRE Share (%) & Surplus Probability";
    el("subChartPill").textContent = hasPrice ? "EUR/MWh + P(Surplus)" : "VRE % + P(Surplus)";
  }

  function renderAll() {
    if (!state.payload) return;
    const bench = state.payload.benchmarks[state.grid][state.horizon];
    const gp = bench.metrics_by_model.GridPulse_CP_Adaptive;
    const series = state.payload.series[state.grid][state.horizon];
    const res = computeWindowSchedule(series);

    // Top KPI cards
    el("kpiMae").textContent = `${gp.mae.toFixed(1)} g/kWh`;
    el("kpiMaeSub").textContent = `${gp.mae_gain_pct_vs_persist >= 0 ? "+" : ""}${gp.mae_gain_pct_vs_persist.toFixed(1)}% vs 24h Pers.`;
    el("kpiCov").textContent = `${(gp.cov80 * 100).toFixed(1)}%`;
    el("kpiCovSub").textContent = `Winkler ${gp.winkler80.toFixed(0)} | Width ${gp.width80.toFixed(0)}`;
    el("kpiAuroc").textContent = bench.curtailment_metrics.auroc.toFixed(3);
    el("kpiAurocSub").textContent = `Brier ${bench.curtailment_metrics.brier.toFixed(3)}`;
    el("kpiCo2").textContent = `-${res.co2CutPct.toFixed(1)}%`;
    el("kpiCo2Sub").textContent = `${Math.round(res.annualTonnes).toLocaleString("en-US")} tCO₂/yr`;
    el("kpiLat").textContent = `${bench.inference_ms_per_1000.toFixed(1)} ms`;

    // Scheduler live outputs
    el("valMwh").textContent = `${state.totalMwh} MWh`;
    el("valMaxMw").textContent = `${state.maxMw.toFixed(1)} MW`;
    el("valLambda").textContent = state.lambda.toFixed(2);
    el("valBeta").textContent = state.beta.toFixed(2);
    el("betaRow").style.opacity = res.hasPrice ? "1" : "0.4";

    el("stCo2Pct").textContent = `-${res.co2CutPct.toFixed(1)}%`;
    el("stTonnes").textContent = `${Math.round(res.annualTonnes).toLocaleString("en-US")} t/yr`;
    el("stOracle").textContent = `${res.oracleCapture.toFixed(0)}%`;
    if (res.annualEur !== null) {
      el("stCostLabel").textContent = "Annual EUR Saved";
      el("stCost").textContent = `€${Math.round(res.annualEur).toLocaleString("en-US")}`;
    } else {
      el("stCostLabel").textContent = "Cost Mode";
      el("stCost").textContent = "Carbon Only";
    }
    el("stUnifKg").textContent = `${Math.round(res.dailyUnifKg).toLocaleString("en-US")} kg/d`;
    el("stCpKg").textContent = `${Math.round(res.dailyCpKg).toLocaleString("en-US")} kg/d`;

    // Ensemble weights pills
    const wp = el("weightsPills");
    wp.innerHTML = "";
    for (const [name, w] of Object.entries(bench.stacker_weights)) {
      const span = document.createElement("span");
      span.className = "pill pill-teal";
      span.textContent = `${name.replace("_Quantile", "")}: ${(w * 100).toFixed(0)}%`;
      wp.appendChild(span);
    }

    // Benchmarks table
    const gridLabel = state.grid === "DE" ? "Germany DE-LU" : "United Kingdom GB";
    el("benchTitle").textContent = `${gridLabel} (${state.horizon.replace("h", "+")}h) Out-of-Sample Benchmarks`;
    const tbody = el("benchBody");
    tbody.innerHTML = "";
    const order = [
      ["Persistence_24h", "24h Persistence"],
      ["PhysicsRidge", "Physics Ridge"],
      ["LightGBM_Quantile", "LightGBM Quantile"],
      ["XGBoost_Quantile", "XGBoost Quantile"],
      ["GridPulse_CQR_Static", "GridPulse Static CQR"],
      ["GridPulse_CP_Adaptive", "GridPulse-CP Adaptive"],
    ];
    for (const [key, label] of order) {
      const m = bench.metrics_by_model[key];
      const tr = document.createElement("tr");
      if (key === "GridPulse_CP_Adaptive") tr.className = "highlight";
      const gain = m.mae_gain_pct_vs_persist !== undefined ? `${m.mae_gain_pct_vs_persist >= 0 ? "+" : ""}${m.mae_gain_pct_vs_persist.toFixed(1)}%` : "0.0%";
      tr.innerHTML = `
        <td>${label}</td>
        <td class="num">${m.mae.toFixed(1)}</td>
        <td class="num">${gain}</td>
        <td class="num">${m.pinball_mean.toFixed(1)}</td>
        <td class="num">${(m.cov80 * 100).toFixed(1)}%</td>
        <td class="num">${m.winkler80.toFixed(0)}</td>
      `;
      tbody.appendChild(tr);
    }

    // Feature importance bars
    const fl = el("featList");
    fl.innerHTML = "";
    const maxImp = Math.max(...bench.top_features.map((f) => f[1]), 0.01);
    for (const [fname, imp] of bench.top_features.slice(0, 8)) {
      const row = document.createElement("div");
      row.className = "feat-row";
      row.innerHTML = `
        <span class="feat-name" title="${fname}">${fname}</span>
        <div class="feat-bar-bg"><div class="feat-bar-fill" style="width:${(imp / maxImp) * 100}%"></div></div>
        <span class="feat-pct">${(imp * 100).toFixed(1)}%</span>
      `;
      fl.appendChild(row);
    }

    el("mainChartTitle").textContent = `${gridLabel} (${state.horizon.replace("h", "+")}h) Conformal Trajectory & Optimal Dispatch`;
    drawMainChart(res);
    drawSubChart(res);
  }

  function bindEvents() {
    el("gridToggle").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-grid]");
      if (!btn) return;
      state.grid = btn.dataset.grid;
      el("gridToggle").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
      renderAll();
    });

    el("horizonToggle").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-h]");
      if (!btn) return;
      state.horizon = btn.dataset.h;
      el("horizonToggle").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
      renderAll();
    });

    el("windowToggle").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-days]");
      if (!btn) return;
      state.days = Number(btn.dataset.days);
      el("windowToggle").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
      renderAll();
    });

    el("profileSelect").addEventListener("change", (e) => {
      const prof = state.payload.profiles.find((p) => p.id === e.target.value);
      if (!prof) return;
      state.profileId = prof.id;
      state.totalMwh = prof.total_mwh;
      state.maxMw = prof.max_mw;
      state.minMw = prof.min_mw;
      el("slMwh").value = String(prof.total_mwh);
      el("slMaxMw").value = String(prof.max_mw);
      renderAll();
    });

    el("slMwh").addEventListener("input", (e) => {
      state.totalMwh = Number(e.target.value);
      if (state.maxMw * 24 < state.totalMwh) {
        state.maxMw = Math.ceil((state.totalMwh / 24) * 2) / 2;
        el("slMaxMw").value = String(state.maxMw);
      }
      renderAll();
    });

    el("slMaxMw").addEventListener("input", (e) => {
      state.maxMw = Number(e.target.value);
      if (state.maxMw * 24 < state.totalMwh) {
        state.totalMwh = Math.floor(state.maxMw * 24);
        el("slMwh").value = String(state.totalMwh);
      }
      renderAll();
    });

    el("slLambda").addEventListener("input", (e) => {
      state.lambda = Number(e.target.value);
      renderAll();
    });

    el("slBeta").addEventListener("input", (e) => {
      state.beta = Number(e.target.value);
      renderAll();
    });

    // Interactive hover tooltip
    const mainWrap = el("mainChartWrap");
    const tip = el("mainTooltip");
    mainWrap.addEventListener("mousemove", (e) => {
      const g = state._chartGeom;
      if (!g) return;
      const rect = mainWrap.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const idx = Math.round(((mx - g.pad.l) / g.cw) * (g.N - 1));
      if (idx < 0 || idx >= g.N) {
        tip.style.display = "none";
        return;
      }
      const s = g.slice;
      const pr = s.price[idx] !== null ? `<br>Price: ${s.price[idx].toFixed(1)} EUR/MWh` : `<br>VRE: ${s.vre[idx].toFixed(1)}%`;
      tip.innerHTML = `
        <strong>${s.t[idx]} UTC</strong><br>
        Actual: ${s.actual[idx].toFixed(1)} g/kWh<br>
        CP Band: [${s.q10[idx].toFixed(0)}, ${s.q50[idx].toFixed(0)}, ${s.q90[idx].toFixed(0)}]<br>
        Dispatch: ${g.sched[idx].toFixed(2)} MW${pr}
      `;
      tip.style.display = "block";
      tip.style.left = `${Math.min(rect.width - 210, Math.max(10, mx + 14))}px`;
      tip.style.top = "12px";
    });
    mainWrap.addEventListener("mouseleave", () => {
      tip.style.display = "none";
    });

    window.addEventListener("resize", () => renderAll());
  }

  async function init() {
    const resp = await fetch("data/dashboard_payload.json");
    state.payload = await resp.json();

    const sel = el("profileSelect");
    state.payload.profiles.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = `${p.name} (${p.total_mwh} MWh/d)`;
      sel.appendChild(opt);
    });

    // Allow URL query parameters for deterministic screenshot capture (?grid=UK&h=h6&profile=green_h2)
    const params = new URLSearchParams(window.location.search);
    if (params.get("grid") && ["DE", "UK"].includes(params.get("grid"))) {
      state.grid = params.get("grid");
      el("gridToggle").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.grid === state.grid));
    }
    if (params.get("h") && ["h1", "h6", "h24"].includes(params.get("h"))) {
      state.horizon = params.get("h");
      el("horizonToggle").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.h === state.horizon));
    }
    if (params.get("profile")) {
      const prof = state.payload.profiles.find((p) => p.id === params.get("profile"));
      if (prof) {
        state.profileId = prof.id;
        state.totalMwh = prof.total_mwh;
        state.maxMw = prof.max_mw;
        state.minMw = prof.min_mw;
        sel.value = prof.id;
        el("slMwh").value = String(prof.total_mwh);
        el("slMaxMw").value = String(prof.max_mw);
      }
    }

    bindEvents();
    renderAll();
  }

  init().catch((err) => {
    console.error("GridPulse UI init error:", err);
  });
})();
