// ============================================================================
// BMS Brain — Unified 6-Step Pre-HIL Workbench Controller
// ============================================================================

const API_BASE = "";

const CASE_META = {
    supermarket: {
        name: "Supermarket Facility",
        short: "Supermarket",
        sizingScript: "battery_optimizer",
        sizingPlot: "optimization_results.png",
        loadCleanScript: "con_cleaner",
        loadCleanPlot: "data_cleaner_con_results.png",
        forecastScript: "forecast_con",
        forecastTargetKey: "con",
        forecastPlot: "forecast_con.png",
        mpcScript: "mpc_supermarket",
        mpcPlot: "mpc_schedule_supermarket.png",
        rtScript: "rt_supermarket",
        rtPlot: "rt_schedule_supermarket.png",
        dssScript: "opendss_supermarket",
        dssDashPlot: "dstcp_96step_supermarket.png",
        dssClassicPlot: "dstcp_classic_4figs_supermarket.png",
        hilScript: "hil_sim_supermarket",
        hilPlot: "hil_sim_96step_supermarket.png",
        cmpPlot: "comparison_dstcp_vs_hil_supermarket.png",
    },
    ev: {
        name: "Lidl Commercial EV",
        short: "Lidl EV",
        sizingScript: "battery_optimizer_ev",
        sizingPlot: "optimization_results_ev.png",
        loadCleanScript: "ev_cleaner",
        loadCleanPlot: "data_cleaner_EV_results.png",
        forecastScript: "forecast_ev",
        forecastTargetKey: "ev",
        forecastPlot: "forecast_ev.png",
        mpcScript: "mpc_ev",
        mpcPlot: "mpc_schedule_ev.png",
        rtScript: "rt_ev",
        rtPlot: "rt_schedule_ev.png",
        dssScript: "opendss_ev",
        dssDashPlot: "dstcp_96step_ev.png",
        dssClassicPlot: "dstcp_classic_4figs_ev.png",
        hilScript: "hil_sim_ev",
        hilPlot: "hil_sim_96step_ev.png",
        cmpPlot: "comparison_dstcp_vs_hil_ev.png",
    },
    caltech_ev: {
        name: "Caltech Campus EV",
        short: "Caltech EV",
        sizingScript: "battery_optimizer_caltech",
        sizingPlot: "optimization_results_caltech.png",
        loadCleanScript: "ev_cleaner",
        loadCleanPlot: "data_cleaner_EV_results.png",
        forecastScript: "forecast_caltech",
        forecastTargetKey: "caltech",
        forecastPlot: "forecast_caltech.png",
        mpcScript: "mpc_caltech",
        mpcPlot: "mpc_schedule_caltech_ev.png",
        rtScript: "rt_caltech",
        rtPlot: "rt_schedule_caltech_ev.png",
        dssScript: "opendss_caltech_ev",
        dssDashPlot: "dstcp_96step_caltech_ev.png",
        dssClassicPlot: "dstcp_classic_4figs_caltech_ev.png",
        hilScript: "hil_sim_caltech_ev",
        hilPlot: "hil_sim_96step_caltech_ev.png",
        cmpPlot: "comparison_dstcp_vs_hil_caltech_ev.png",
    },
};

let activeCase = "supermarket";
let activeStep = 1;
let step1Viz = "sizing";
let step2Viz = "asset";
let step5Viz = "dash";

let activePolls = {};
let systemState = {};
let cacheData = {
    sizing: {},
    forecast: {},
    tuning: {},
    mpc: {},
    rt: {},
    opendss: { tcp_online: false, cases: {} },
    preHil: {},
    compare: {},
};

// ============================================================================
// INITIALIZATION
// ============================================================================

document.addEventListener("DOMContentLoaded", () => {
    selectCase("supermarket", false);
    refreshAllMetrics();
    updateSystemStatus();
    setInterval(updateSystemStatus, 2000);
});

async function refreshAllMetrics() {
    await Promise.all([
        loadSizingMetrics(),
        loadForecastMetrics(),
        loadTuningMetrics(),
        loadMPCMetrics(),
        loadRTMetrics(),
        loadOpenDSSMetrics(),
        loadPreHILStatus(),
        loadComparisonMetrics(),
    ]);
    renderActiveCaseViews();
}

// ============================================================================
// NAVIGATION & GLOBAL CASE / DATE CONTROLS
// ============================================================================

function selectCase(caseKey, reloadPreHil = true) {
    if (!CASE_META[caseKey]) return;
    activeCase = caseKey;

    document.querySelectorAll("#global-case-switcher .case-pill").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.case === caseKey);
    });

    const meta = CASE_META[activeCase];
    document.querySelectorAll(".active-case-name").forEach((el) => {
        el.textContent = meta.name;
    });

    const setTxt = (id, txt) => {
        const el = document.getElementById(id);
        if (el) el.textContent = txt;
    };
    setTxt("btn-step1-sizing", `🔋 Run Sizing (${meta.short})`);
    setTxt("btn-step2-asset", `🔮 Forecast ${meta.short}`);
    setTxt("btn-step3-mpc", `🎯 Run ${meta.short} MPC`);
    setTxt("btn-step4-rt", `⚡ Run ${meta.short} RT`);
    setTxt("btn-step5-dss", `🔌 Run ${meta.short} (96 Steps)`);
    setTxt("btn-load-dss-case", `📂 Load ${meta.short} in OpenDSS-G`);
    setTxt("btn-step6-hil", `🧪 Run ${meta.short} Loopback (96 Steps)`);

    renderActiveCaseViews();
    if (reloadPreHil) {
        loadPreHILStatus();
        loadComparisonMetrics();
    }
}

function goToStep(stepNum) {
    activeStep = Math.max(1, Math.min(6, Number(stepNum)));

    for (let i = 1; i <= 6; i++) {
        const btn = document.getElementById(`step-btn-${i}`);
        const panel = document.getElementById(`step-panel-${i}`);
        if (btn) btn.classList.toggle("active", i === activeStep);
        if (panel) panel.classList.toggle("active", i === activeStep);
    }

    if (activeStep === 1) loadSizingMetrics();
    if (activeStep === 2) { loadForecastMetrics(); loadTuningMetrics(); }
    if (activeStep === 3) loadMPCMetrics();
    if (activeStep === 4) loadRTMetrics();
    if (activeStep === 5) loadOpenDSSMetrics();
    if (activeStep === 6) {
        loadPreHILStatus();
        loadComparisonMetrics();
    }
}

function getSelectedDate() {
    const inp = document.getElementById("global-date-input");
    return inp && inp.value ? inp.value : "2024-10-24";
}

function onPresetDateChange(val) {
    if (val && val !== "custom") {
        const inp = document.getElementById("global-date-input");
        if (inp) inp.value = val;
    }
}

function onCustomDateInputChange(val) {
    const sel = document.getElementById("global-date-preset");
    if (!sel || !val) return;
    const match = Array.from(sel.options).some((o) => o.value === val);
    sel.value = match ? val : "custom";
}

function updatePreHILButtonText() {
    const chk = document.getElementById("chk-include-offline");
    const btn = document.getElementById("btn-run-prehil");
    if (!btn) return;
    btn.textContent = chk && chk.checked
        ? "🚀 Run Full Pre-HIL (Steps 1 → 5)"
        : "🚀 Run Pre-HIL (MPC → RT → OpenDSS)";
}

// ============================================================================
// IMAGE HELPERS & SUB-TAB SWITCHERS
// ============================================================================

function setPlotImage(imgId, plotFilename) {
    const img = document.getElementById(imgId);
    if (!img) return;
    const placeholder = img.parentElement ? img.parentElement.querySelector(".img-placeholder") : null;
    img.style.display = "block";
    if (placeholder) placeholder.classList.add("hidden");
    img.src = `${API_BASE}/api/plots/${plotFilename}?t=${Date.now()}`;
}

function handleImgError(img) {
    img.style.display = "none";
    const placeholder = img.parentElement ? img.parentElement.querySelector(".img-placeholder") : null;
    if (placeholder) {
        placeholder.classList.remove("hidden");
    }
}

function switchStep1Viz(mode) {
    step1Viz = mode;
    document.querySelectorAll("#s1-viz-tabs .sub-tab").forEach((b) => {
        b.classList.toggle("active", b.dataset.viz === mode);
    });
    const single = document.getElementById("s1-viz-single");
    const compare = document.getElementById("s1-viz-compare");
    const meta = CASE_META[activeCase];

    if (mode === "compare") {
        single.classList.add("hidden");
        compare.classList.remove("hidden");
        setPlotImage("s1-cmp-sm", CASE_META.supermarket.sizingPlot);
        setPlotImage("s1-cmp-ev", CASE_META.ev.sizingPlot);
        setPlotImage("s1-cmp-ce", CASE_META.caltech_ev.sizingPlot);
    } else {
        compare.classList.add("hidden");
        single.classList.remove("hidden");
        const file = mode === "pv"
            ? "data_cleaner_results.png"
            : (mode === "load" ? meta.loadCleanPlot : meta.sizingPlot);
        setPlotImage("s1-plot-img", file);
    }
}

function switchStep2Viz(mode) {
    step2Viz = mode;
    document.querySelectorAll("#s2-viz-tabs .sub-tab").forEach((b) => {
        b.classList.toggle("active", b.dataset.viz === mode);
    });
    const meta = CASE_META[activeCase];
    const map = {
        asset: meta.forecastPlot,
        pv: "forecast_pv.png",
        scorecard: "forecast_scorecard.png",
        tuning: "tuning_comparison_dashboard.png",
    };
    setPlotImage("s2-plot-img", map[mode] || meta.forecastPlot);
}

function switchStep5Viz(mode) {
    step5Viz = mode;
    document.querySelectorAll("#s5-viz-tabs .sub-tab").forEach((b) => {
        b.classList.toggle("active", b.dataset.viz === mode);
    });
    const meta = CASE_META[activeCase];
    setPlotImage("s5-plot-img", mode === "classic" ? meta.dssClassicPlot : meta.dssDashPlot);
}

function toggleCompare(panelId) {
    const el = document.getElementById(panelId);
    if (el) el.classList.toggle("hidden");
}

function toggleDrawer(boxId) {
    const box = document.getElementById(boxId);
    if (!box) return;
    const header = box.previousElementSibling;
    box.classList.toggle("collapsed");
    if (header) header.classList.toggle("collapsed");
}

function togglePipelineLogDrawer() {
    const box = document.getElementById("log-pipeline");
    if (box) box.classList.toggle("collapsed");
}

function copyLogs(key) {
    const box = document.getElementById(`log-${key}`);
    if (!box) return;
    navigator.clipboard.writeText(box.querySelector("pre").textContent).catch(() => {});
}

// ============================================================================
// RENDER ACTIVE CASE METRICS & GRAPHS
// ============================================================================

function renderSizingView() {
    const sz = cacheData.sizing[activeCase];
    document.getElementById("s1-capacity").textContent = sz ? `${Number(sz.E_B_max).toFixed(2)} kWh` : "-- kWh";
    document.getElementById("s1-power").textContent = sz ? `${Number(sz.P_B_max).toFixed(2)} kW` : "-- kW";
    const capex = sz ? (sz.battery_capex_eur ?? (500 * Number(sz.E_B_max) + 100 * Number(sz.P_B_max))) : null;
    document.getElementById("s1-capex").textContent = capex != null
        ? `€${Number(capex).toLocaleString(undefined, { maximumFractionDigits: 0 })}`
        : "-- €";
    const szCost = sz ? (sz.annualized_cost_eur ?? sz.annual_cost) : null;
    document.getElementById("s1-cost").textContent = szCost != null
        ? `€${Number(szCost).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
        : "-- €";
    const pbEl = document.getElementById("s1-payback");
    if (sz && sz.payback_years != null) {
        const savedYr = sz.annual_opex_saved_eur != null
            ? ` (€${Number(sz.annual_opex_saved_eur).toLocaleString(undefined, { maximumFractionDigits: 0 })}/yr)`
            : "";
        pbEl.textContent = `${Number(sz.payback_years).toFixed(1)} yrs${savedYr}`;
    } else {
        pbEl.textContent = "-- yrs";
    }
}

function renderActiveCaseViews() {
    const meta = CASE_META[activeCase];

    // Step 1: Sizing KPIs & Plot
    renderSizingView();
    switchStep1Viz(step1Viz);

    // Step 2: Forecasting Table highlight & Plot
    renderForecastTable();
    switchStep2Viz(step2Viz);

    // Step 3: MPC KPIs, Comparison & Plot
    renderMPCView();
    setPlotImage("s3-plot-img", meta.mpcPlot);

    // Step 4: RT KPIs, Comparison & Plot
    renderRTView();
    setPlotImage("s4-plot-img", meta.rtPlot);

    // Step 5: OpenDSS KPIs, Comparison & Plot
    renderOpenDSSView();
    switchStep5Viz(step5Viz);

    // Step 6: Pre-HIL Readiness, Loopback Plot & DSTCP vs HIL Comparison
    renderPreHILView();
    setPlotImage("s6-plot-img", meta.hilPlot);
    renderComparisonView();
    setPlotImage("s6-cmp-plot-img", meta.cmpPlot);
}

// ============================================================================
// API DATA LOADERS
// ============================================================================

async function loadSizingMetrics() {
    try {
        const res = await fetch(`${API_BASE}/api/sizing/metrics`);
        if (res.ok) cacheData.sizing = await res.json();
        renderSizingView();
    } catch (e) { console.error(e); }
}

async function loadForecastMetrics() {
    try {
        const res = await fetch(`${API_BASE}/api/forecast/metrics`);
        if (res.ok) cacheData.forecast = await res.json();
        renderForecastTable();
    } catch (e) { console.error(e); }
}

function renderForecastTable() {
    const tbody = document.querySelector("#forecast-metrics-table tbody");
    if (!tbody) return;
    const data = cacheData.forecast || {};
    const keys = Object.keys(data);
    if (!keys.length) {
        tbody.innerHTML = `<tr><td colspan="8" class="muted-cell">No forecast metrics yet. Run Forecaster above.</td></tr>`;
        return;
    }
    const activeTarget = CASE_META[activeCase].forecastTargetKey;
    tbody.innerHTML = keys.map((k) => {
        const item = data[k];
        const bestM = item.best_model;
        const st = item.models[bestM];
        const r2 = st.r2;
        const hl = (k === activeTarget || k === "pv") ? "row-highlight" : "";
        const wape = st.wape_pct !== undefined ? `${st.wape_pct.toFixed(1)}%` : "--";
        const bias = st.energy_bias_pct !== undefined ? `${st.energy_bias_pct > 0 ? "+" : ""}${st.energy_bias_pct.toFixed(1)}%` : "--";
        const lvl = r2 >= 0.7 ? "High" : (r2 >= 0.3 ? "Moderate" : "Sparse");
        return `<tr class="${hl}">
            <td><strong>${item.target_name}</strong>${k === activeTarget ? " <small class='val-cyan'>(Active)</small>" : ""}</td>
            <td><code>${bestM}</code></td>
            <td class="${r2 >= 0.7 ? "val-green" : (r2 >= 0.3 ? "val-amber" : "val-red")}">${r2.toFixed(4)}</td>
            <td>${st.mae.toFixed(2)} ${item.unit}</td>
            <td>${st.rmse.toFixed(2)} ${item.unit}</td>
            <td>${wape}</td>
            <td>${bias}</td>
            <td>${lvl}</td>
        </tr>`;
    }).join("");
}

async function loadTuningMetrics() {
    try {
        const res = await fetch(`${API_BASE}/api/tuning/results`);
        if (!res.ok) return;
        const data = await res.json();
        const tbody = document.querySelector("#tuning-metrics-table tbody");
        if (!tbody) return;
        if (!data || !data.comparisons || !data.comparisons.length) {
            tbody.innerHTML = `<tr><td colspan="8" class="muted-cell">No Optuna tuning results found.</td></tr>`;
            return;
        }
        tbody.innerHTML = data.comparisons.map((r) => `<tr>
            <td><strong>${r.target_name}</strong></td>
            <td><code>${r.model}</code></td>
            <td>${r.default_r2.toFixed(4)}</td>
            <td class="val-green">${r.tuned_r2.toFixed(4)}</td>
            <td class="${r.r2_delta >= 0 ? "val-green" : "val-red"}">${r.r2_delta >= 0 ? "+" : ""}${r.r2_delta.toFixed(4)}</td>
            <td>${r.default_mae.toFixed(3)} kW</td>
            <td>${r.tuned_mae.toFixed(3)} kW</td>
            <td class="${r.mae_improvement_pct >= 0 ? "val-green" : "val-red"}">${r.mae_improvement_pct >= 0 ? "+" : ""}${r.mae_improvement_pct.toFixed(2)}%</td>
        </tr>`).join("");
    } catch (e) { console.error(e); }
}

async function loadMPCMetrics() {
    try {
        const res = await fetch(`${API_BASE}/api/mpc/metrics`);
        if (res.ok) cacheData.mpc = await res.json();
        renderMPCView();
        setPlotImage("s3-plot-img", CASE_META[activeCase].mpcPlot);
    } catch (e) { console.error(e); }
}

function renderMPCView() {
    const c = cacheData.mpc[activeCase];
    if (c) {
        document.getElementById("s3-sizing").textContent = `${c.sizing.E_B_max.toFixed(1)} kWh / ${c.sizing.P_B_max.toFixed(1)} kW`;
        document.getElementById("s3-grid-energy").textContent = `${c.summary.grid_energy_imported_kwh.toFixed(2)} kWh`;
        document.getElementById("s3-grid-cost").textContent = `EUR ${c.summary.total_grid_cost_eur.toFixed(2)}`;
        document.getElementById("s3-deg-cost").textContent = `EUR ${c.summary.total_battery_degradation_cost_eur.toFixed(4)}`;

        const eSavedEl = document.getElementById("s3-energy-saved");
        const cSavedEl = document.getElementById("s3-cost-saved");
        if (c.summary.energy_saved_kwh != null) {
            const ek = Number(c.summary.energy_saved_kwh);
            const ep = Number(c.summary.energy_saved_pct ?? 0);
            eSavedEl.textContent = `${ek >= 0 ? "+" : ""}${ek.toFixed(1)} kWh (${ep.toFixed(1)}%)`;
            eSavedEl.className = `kpi-value small-val ${ek >= 0 ? "val-green" : "val-red"}`;
        } else {
            eSavedEl.textContent = "--";
        }
        if (c.summary.net_cost_saved_eur != null) {
            const ck = Number(c.summary.net_cost_saved_eur);
            const cp = Number(c.summary.net_cost_saved_pct ?? 0);
            cSavedEl.textContent = `EUR ${ck >= 0 ? "+" : ""}${ck.toFixed(2)} (${cp.toFixed(1)}%)`;
            cSavedEl.className = `kpi-value small-val ${ck >= 0 ? "val-green" : "val-red"}`;
        } else {
            cSavedEl.textContent = "--";
        }
    } else {
        ["s3-sizing", "s3-grid-energy", "s3-grid-cost", "s3-deg-cost", "s3-energy-saved", "s3-cost-saved"].forEach(
            (id) => (document.getElementById(id).textContent = "--")
        );
    }

    const tbody = document.querySelector("#s3-compare-table tbody");
    if (tbody) {
        tbody.innerHTML = ["supermarket", "ev", "caltech_ev"].map((k) => {
            const d = cacheData.mpc[k];
            if (!d) return `<tr><td>${CASE_META[k].name}</td><td colspan="6" class="muted-cell">Not run yet</td></tr>`;
            const eSaved = d.summary.energy_saved_kwh != null
                ? `${Number(d.summary.energy_saved_kwh).toFixed(1)} kWh (${Number(d.summary.energy_saved_pct ?? 0).toFixed(1)}%)`
                : "--";
            const cSaved = d.summary.net_cost_saved_eur != null
                ? `EUR ${Number(d.summary.net_cost_saved_eur).toFixed(2)} (${Number(d.summary.net_cost_saved_pct ?? 0).toFixed(1)}%)`
                : "--";
            return `<tr class="${k === activeCase ? "row-highlight" : ""}">
                <td><strong>${CASE_META[k].name}</strong></td>
                <td>${d.date || "--"}</td>
                <td>${d.sizing.E_B_max.toFixed(1)} kWh / ${d.sizing.P_B_max.toFixed(1)} kW</td>
                <td>${d.summary.grid_energy_imported_kwh.toFixed(2)} kWh</td>
                <td class="val-amber">EUR ${d.summary.total_grid_cost_eur.toFixed(2)}</td>
                <td class="val-green">${eSaved}</td>
                <td class="val-green">${cSaved}</td>
            </tr>`;
        }).join("");
    }
}

async function loadRTMetrics() {
    try {
        const res = await fetch(`${API_BASE}/api/rt/metrics`);
        if (res.ok) cacheData.rt = await res.json();
        renderRTView();
        setPlotImage("s4-plot-img", CASE_META[activeCase].rtPlot);
    } catch (e) { console.error(e); }
}

function renderRTView() {
    const c = cacheData.rt[activeCase];
    if (c) {
        const rt = c.real_time_actual;
        const mpc = c.scheduled_mpc;
        const delta = c.comparison_delta || {};
        document.getElementById("s4-grid-cost").textContent = `EUR ${rt.grid_cost_eur.toFixed(2)}`;
        document.getElementById("s4-mpc-cost").textContent = `EUR ${mpc.grid_cost_eur.toFixed(2)}`;

        const savedEl = document.getElementById("s4-realized-saved");
        if (rt.net_cost_saved_eur != null) {
            const ck = Number(rt.net_cost_saved_eur);
            const ek = Number(rt.energy_saved_kwh ?? 0);
            savedEl.textContent = `EUR ${ck >= 0 ? "+" : ""}${ck.toFixed(2)} (${ek >= 0 ? "+" : ""}${ek.toFixed(1)} kWh)`;
            savedEl.className = `kpi-value small-val ${ck >= 0 ? "val-green" : "val-red"}`;
        } else {
            savedEl.textContent = "--";
        }

        const utilTxt = rt.pv_utilization_pct != null ? ` (${Number(rt.pv_utilization_pct).toFixed(1)}% used)` : "";
        document.getElementById("s4-curt").textContent = `${rt.curtailed_solar_kwh.toFixed(1)} kWh${utilTxt}`;

        const peakRt = delta.peak_grid_power_rt_kw != null ? `${Number(delta.peak_grid_power_rt_kw).toFixed(1)} kW` : "--";
        const peakMpc = delta.peak_grid_power_sch_kw != null ? ` (MPC: ${Number(delta.peak_grid_power_sch_kw).toFixed(1)})` : "";
        document.getElementById("s4-peak-grid").textContent = `${peakRt}${peakMpc}`;

        const rtSoc = rt.final_soc != null ? `${(Number(rt.final_soc) * 100).toFixed(1)}%` : "--";
        const mpcSoc = mpc.final_soc != null ? `${(Number(mpc.final_soc) * 100).toFixed(1)}%` : "--";
        document.getElementById("s4-final-soc").textContent = `${rtSoc} / ${mpcSoc}`;
    } else {
        ["s4-grid-cost", "s4-mpc-cost", "s4-realized-saved", "s4-curt", "s4-peak-grid", "s4-final-soc"].forEach(
            (id) => (document.getElementById(id).textContent = "--")
        );
    }

    const tbody = document.querySelector("#s4-compare-table tbody");
    if (tbody) {
        tbody.innerHTML = ["supermarket", "ev", "caltech_ev"].map((k) => {
            const d = cacheData.rt[k];
            if (!d) return `<tr><td>${CASE_META[k].name}</td><td colspan="6" class="muted-cell">Not run yet</td></tr>`;
            const rt = d.real_time_actual;
            const delta = d.comparison_delta || {};
            const curtTxt = rt.pv_utilization_pct != null
                ? `${rt.curtailed_solar_kwh.toFixed(1)} kWh (${Number(rt.pv_utilization_pct).toFixed(1)}% used)`
                : `${rt.curtailed_solar_kwh.toFixed(1)} kWh`;
            const peakTxt = delta.peak_grid_power_rt_kw != null
                ? `${Number(delta.peak_grid_power_rt_kw).toFixed(1)} kW`
                : "--";
            const savedTxt = rt.net_cost_saved_eur != null
                ? `EUR ${Number(rt.net_cost_saved_eur) >= 0 ? "+" : ""}${Number(rt.net_cost_saved_eur).toFixed(2)} (${Number(rt.energy_saved_kwh ?? 0) >= 0 ? "+" : ""}${Number(rt.energy_saved_kwh ?? 0).toFixed(1)} kWh)`
                : "--";
            const savedCls = (rt.net_cost_saved_eur ?? 0) >= 0 ? "val-green" : "val-red";
            return `<tr class="${k === activeCase ? "row-highlight" : ""}">
                <td><strong>${CASE_META[k].name}</strong></td>
                <td>${d.date || "--"}</td>
                <td class="val-amber">EUR ${rt.grid_cost_eur.toFixed(2)}</td>
                <td>EUR ${d.scheduled_mpc.grid_cost_eur.toFixed(2)}</td>
                <td class="val-cyan">${curtTxt}</td>
                <td>${peakTxt}</td>
                <td class="${savedCls}">${savedTxt}</td>
            </tr>`;
        }).join("");
    }
}

async function loadOpenDSSMetrics() {
    try {
        const res = await fetch(`${API_BASE}/api/opendss/metrics`);
        if (res.ok) cacheData.opendss = await res.json();
        updateTCPBadges(Boolean(cacheData.opendss.tcp_online));
        renderOpenDSSView();
        switchStep5Viz(step5Viz);
    } catch (e) { console.error(e); }
}

function formatOpenDSSModeLabel(src) {
    const s = (src || "rt").toLowerCase();
    if (s === "rt") return "Mode C (RT)";
    if (s === "mpc") return "Mode B (MPC)";
    return "Mode A (Greedy)";
}

function renderOpenDSSView() {
    const cases = cacheData.opendss.cases || {};
    const c = cases[activeCase];
    const runBadge = document.getElementById("s5-run-badge");
    const pccBadge = document.getElementById("s5-pcc-badge");

    if (c) {
        const pctRated = c.installed_load_kw > 0 ? Math.round((c.peak_load_kw / c.installed_load_kw) * 100) : 0;
        document.getElementById("s5-load").textContent = `${c.peak_load_kw.toFixed(1)} kW (${pctRated}% of ${c.installed_load_kw.toFixed(0)} kW)`;
        document.getElementById("s5-grid-energy").textContent = `${c.total_grid_imported_kwh.toFixed(1)} kWh`;
        document.getElementById("s5-peak-grid").textContent = c.peak_grid_pcc_kw != null ? `${Number(c.peak_grid_pcc_kw).toFixed(1)} kW` : "--";
        const utilTxt = c.pv_utilization_pct != null ? ` (${Number(c.pv_utilization_pct).toFixed(1)}% used)` : "";
        document.getElementById("s5-curt").textContent = `${c.total_pv_curtailed_kwh.toFixed(1)} kWh${utilTxt}`;
        document.getElementById("s5-volt").textContent = `${c.v_common_min_pu.toFixed(3)} – ${c.v_common_max_pu.toFixed(3)} pu`;

        if (runBadge) {
            runBadge.className = "status-badge running";
            runBadge.textContent = `Last Run: ${formatOpenDSSModeLabel(c.source)}${c.date ? ` | ${c.date}` : ""}`;
        }
        if (pccBadge) {
            pccBadge.className = `status-badge ${c.zero_reinjection_passed ? "success" : "error"}`;
            pccBadge.textContent = `Zero Export: ${c.zero_reinjection_passed ? "PASS" : "VIOLATED"} (Min PCC ${c.min_pcc_kw.toFixed(2)} kW)`;
        }
    } else {
        ["s5-load", "s5-grid-energy", "s5-peak-grid", "s5-curt", "s5-volt"].forEach(
            (id) => (document.getElementById(id).textContent = "--")
        );
        if (runBadge) { runBadge.className = "status-badge idle"; runBadge.textContent = "Last Run: --"; }
        if (pccBadge) { pccBadge.className = "status-badge idle"; pccBadge.textContent = "Zero Export: --"; }
    }

    const tbody = document.querySelector("#s5-compare-table tbody");
    if (tbody) {
        tbody.innerHTML = ["supermarket", "ev", "caltech_ev"].map((k) => {
            const d = cases[k];
            if (!d) return `<tr><td>${CASE_META[k].name}</td><td colspan="7" class="muted-cell">Not run yet</td></tr>`;
            const peakGrid = d.peak_grid_pcc_kw != null ? `${Number(d.peak_grid_pcc_kw).toFixed(1)} kW` : "--";
            const curtTxt = d.pv_utilization_pct != null
                ? `${d.total_pv_curtailed_kwh.toFixed(1)} kWh (${Number(d.pv_utilization_pct).toFixed(1)}% used)`
                : `${d.total_pv_curtailed_kwh.toFixed(1)} kWh`;
            return `<tr class="${k === activeCase ? "row-highlight" : ""}">
                <td><strong>${CASE_META[k].name}</strong></td>
                <td>${d.date || "--"}</td>
                <td>${formatOpenDSSModeLabel(d.source)}</td>
                <td>${peakGrid}</td>
                <td class="val-cyan">${curtTxt}</td>
                <td class="val-amber">${d.total_grid_imported_kwh.toFixed(1)} kWh</td>
                <td class="${d.zero_reinjection_passed ? "val-green" : "val-red"}">${d.min_pcc_kw.toFixed(3)} kW</td>
                <td>${d.v_common_min_pu.toFixed(3)} – ${d.v_common_max_pu.toFixed(3)} pu</td>
            </tr>`;
        }).join("");
    }
}

async function loadPreHILStatus() {
    try {
        const res = await fetch(`${API_BASE}/api/pre_hil_status?mode=${activeCase}`);
        if (res.ok) cacheData.preHil = await res.json();
        updateTCPBadges(Boolean(cacheData.preHil.tcp_online));
        renderPreHILView();
        setPlotImage("s6-plot-img", CASE_META[activeCase].hilPlot);
    } catch (e) { console.error(e); }
}

function renderPreHILView() {
    const st = cacheData.preHil || {};
    const ready = st.ready || {};
    const dates = st.dates || {};

    const setPill = (id, ok, label) => {
        const el = document.getElementById(id);
        if (!el) return;
        el.className = `ready-pill ${ok ? "ready-ok" : "ready-warn"}`;
        el.textContent = `${ok ? "✅" : "⚠️"} ${label}`;
    };

    setPill("chk-ready-sizing", Boolean(ready.sizing), "Battery Sizing");
    setPill("chk-ready-mpc", Boolean(ready.mpc), `MPC Schedule${dates.mpc ? ` (${dates.mpc})` : ""}`);
    setPill("chk-ready-rt", Boolean(ready.rt), `4-Layer RT${dates.rt ? ` (${dates.rt})` : ""}`);
    setPill("chk-ready-loadshape", Boolean(ready.loadshape), "LoadShape.dss Synced");
    setPill("chk-ready-tcp", Boolean(st.tcp_online), st.tcp_online ? "OpenDSS TCP 6345 ONLINE" : "OpenDSS TCP 6345 OFFLINE");
    const lvSteps = Number(st.hil_labview_steps || 0);
    setPill("chk-ready-lv-csv", Boolean(ready.hil_labview), lvSteps > 0 ? `LabVIEW HIL CSV (${lvSteps} steps)` : "LabVIEW HIL CSV Missing");

    const sum = st.hil_sim_summary;
    if (sum) {
        document.getElementById("s6-ia").textContent = `${sum.max_i_a.toFixed(1)} A`;
        document.getElementById("s6-ib").textContent = `${sum.max_i_b.toFixed(1)} A`;
        document.getElementById("s6-ic").textContent = `±${sum.max_i_c.toFixed(1)} A`;
        document.getElementById("s6-ki").textContent = `≤ ${sum.recommended_scale_k_i.toFixed(4)}`;
        const pccEl = document.getElementById("s6-pcc");
        pccEl.textContent = `${sum.min_pcc_kw.toFixed(4)} kW [${sum.zero_reinjection_passed ? "PASS" : "FAIL"}]`;
        pccEl.className = `kpi-value ${sum.zero_reinjection_passed ? "val-green" : "val-red"}`;
        document.getElementById("s6-soc").textContent = `${sum.final_soc_pct.toFixed(1)}%`;
    } else {
        ["s6-ia", "s6-ib", "s6-ic", "s6-ki", "s6-pcc", "s6-soc"].forEach(
            (id) => (document.getElementById(id).textContent = "--")
        );
    }

    // Update stepper completion dots from ready flags
    updateStepperReadiness(ready, st.tcp_online);
}

async function loadComparisonMetrics() {
    try {
        const res = await fetch(`${API_BASE}/api/compare/metrics?mode=${activeCase}`);
        if (res.ok) cacheData.compare[activeCase] = await res.json();
        renderComparisonView();
        setPlotImage("s6-cmp-plot-img", CASE_META[activeCase].cmpPlot);
    } catch (e) { console.error(e); }
}

function renderComparisonView() {
    const m = cacheData.compare[activeCase];
    if (m && m.compared_steps) {
        document.getElementById("cmp-steps").textContent = `${m.compared_steps} / 96`;
        document.getElementById("cmp-mae-pv").textContent = `${m.mae_pv_kw.toFixed(2)} kW`;
        document.getElementById("cmp-mae-bat").textContent = `${m.mae_bat_kw.toFixed(2)} kW`;
        document.getElementById("cmp-mae-pcc").textContent = `${m.mae_pcc_kw.toFixed(2)} kW`;
        document.getElementById("cmp-soc-v").textContent = `${m.mae_soc_pct.toFixed(2)}% / ${m.max_v_common_diff_pu.toFixed(5)} pu`;
        const pccEl = document.getElementById("cmp-pcc-pass");
        pccEl.textContent = `${m.hil_min_pcc_kw.toFixed(3)} kW [${m.hil_zero_reinjection_passed ? "PASS" : "FAIL"}]`;
        pccEl.className = `kpi-value ${m.hil_zero_reinjection_passed ? "val-green" : "val-red"}`;
    } else {
        ["cmp-steps", "cmp-mae-pv", "cmp-mae-bat", "cmp-mae-pcc", "cmp-soc-v", "cmp-pcc-pass"].forEach(
            (id) => { const el = document.getElementById(id); if (el) el.textContent = "--"; }
        );
    }
}

async function generateDSTCPvsHILComparison() {
    const btn = document.getElementById("btn-generate-cmp");
    const toast = document.getElementById("cmp-feedback");
    if (btn) { btn.disabled = true; btn.textContent = "Generating Graphs..."; }
    if (toast) {
        toast.className = "toast-inline";
        toast.textContent = `Comparing dstcp_96step_${activeCase}.csv vs hil_labview_96step_${activeCase}.csv...`;
        toast.classList.remove("hidden");
    }
    try {
        const res = await fetch(`${API_BASE}/api/compare/dstcp_hil`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ mode: activeCase }),
        });
        const data = await res.json();
        if (res.ok && data.ok) {
            cacheData.compare[activeCase] = data.metrics;
            renderComparisonView();
            setPlotImage("s6-cmp-plot-img", CASE_META[activeCase].cmpPlot);
            if (toast) {
                toast.className = "toast-inline ok";
                toast.textContent = `✅ Generated 4-panel comparison across ${data.metrics.compared_steps} matched steps (MAE PCC = ${data.metrics.mae_pcc_kw.toFixed(2)} kW, MAE SoC = ${data.metrics.mae_soc_pct.toFixed(2)}%).`;
            }
        } else {
            if (toast) {
                toast.className = "toast-inline err";
                toast.textContent = `⚠️ ${data.error || "Comparison failed."}`;
            }
        }
    } catch (err) {
        if (toast) {
            toast.className = "toast-inline err";
            toast.textContent = `⚠️ Server error: ${err.message}`;
        }
    } finally {
        if (btn) { btn.disabled = false; btn.textContent = "📊 Generate Comparison Graphs"; }
    }
}

function updateTCPBadges(isOnline) {
    const dot = document.getElementById("header-tcp-dot");
    const txt = document.getElementById("header-tcp-text");
    if (dot) dot.className = `status-indicator ${isOnline ? "online" : "offline"}`;
    if (txt) txt.textContent = isOnline ? "DSTCP 6345: ONLINE" : "DSTCP 6345: OFFLINE";
}

function updateOpenDSSModeDescription() {
    const sel = document.getElementById("opendss-source-select");
    const banner = document.getElementById("opendss-mode-banner");
    if (!sel || !banner) return;
    if (sel.value === "rt") {
        banner.innerHTML = "<strong>Mode C (RT Closed-Loop):</strong> Probes uncurtailed PV &amp; Load from OpenDSS-G at +7.5m, computes 4-layer RT compensation against MPC, and sends Battery &amp; <code>%Pmpp</code> commands at +15m.";
    } else if (sel.value === "mpc") {
        banner.innerHTML = "<strong>Mode B (MPC Schedule):</strong> Dispatches the Day-Ahead IPOPT MPC schedule with SoC bounds [20%, 90%] and active <code>%Pmpp</code> zero-reinjection curtailment.";
    } else {
        banner.innerHTML = "<strong>Mode A (Autonomous LoadShape):</strong> Local greedy BMS directly on OpenDSS-G profiles (no MPC lookahead).";
    }
}

// ============================================================================
// EXECUTION TRIGGERS (SINGLE STEP, LOAD IN OPENDSS-G, ONE-CLICK PRE-HIL)
// ============================================================================

function runActiveCaseSizing() { runScript(CASE_META[activeCase].sizingScript); }
function runActiveLoadCleaner() { runScript(CASE_META[activeCase].loadCleanScript); }
function runActiveForecast() { runScript(CASE_META[activeCase].forecastScript); }
function runActiveMPC() { runScript(CASE_META[activeCase].mpcScript); }
function runActiveRT() { runScript(CASE_META[activeCase].rtScript); }

async function loadCaseInOpenDSS() {
    const toast = document.getElementById("dss-load-feedback");
    if (toast) {
        toast.className = "toast-inline";
        toast.textContent = `Sending compile command for ${CASE_META[activeCase].name} to OpenDSS-G...`;
        toast.classList.remove("hidden");
    }
    try {
        const res = await fetch(`${API_BASE}/api/opendss/load_case`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ mode: activeCase }),
        });
        const data = await res.json();
        if (toast) {
            toast.className = `toast-inline ${data.ok ? "ok" : "err"}`;
            toast.textContent = data.ok ? `✅ ${data.message}` : `⚠️ ${data.message}`;
        }
        loadOpenDSSMetrics();
    } catch (err) {
        if (toast) {
            toast.className = "toast-inline err";
            toast.textContent = `⚠️ Failed to contact server: ${err.message}`;
        }
    }
}

async function runActiveOpenDSS() {
    const meta = CASE_META[activeCase];
    const sourceSel = document.getElementById("opendss-source-select");
    const payload = {
        script: meta.dssScript,
        date: getSelectedDate(),
        source: sourceSel ? sourceSel.value : "rt",
        no_compile: Boolean(document.getElementById("opendss-no-compile")?.checked),
        show_plots: Boolean(document.getElementById("opendss-show-plots")?.checked),
    };
    await triggerRun(payload, meta.dssScript, "log-step5");
}

async function runActiveHILSim() {
    const meta = CASE_META[activeCase];
    const payload = {
        script: meta.hilScript,
        date: getSelectedDate(),
        source: "rt",
        use_opendss: Boolean(document.getElementById("hil-use-opendss")?.checked),
        noise_pct: parseFloat(document.getElementById("hil-noise-pct")?.value || "0.0") || 0.0,
    };
    await triggerRun(payload, meta.hilScript, "log-step6");
}

async function runScript(scriptKey) {
    const logTarget = mapScriptToLogBox(scriptKey);
    await triggerRun({ script: scriptKey, date: getSelectedDate() }, scriptKey, logTarget);
}

async function runPreHILPipeline() {
    const includeOffline = Boolean(document.getElementById("chk-include-offline")?.checked);
    const sourceSel = document.getElementById("opendss-source-select");
    const payload = {
        script: "pre_hil_pipeline",
        mode: activeCase,
        date: getSelectedDate(),
        include_offline: includeOffline,
        opendss_source: sourceSel ? sourceSel.value : "rt",
    };

    try {
        const res = await fetch(`${API_BASE}/api/run`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) {
            alert(data.error || "Could not start Pre-HIL pipeline.");
            return;
        }
        const banner = document.getElementById("pipeline-banner");
        if (banner) banner.classList.remove("hidden");
        startLogPolling("pipeline", "log-pipeline");
        updateSystemStatus();
    } catch (err) {
        alert("Server error: " + err.message);
    }
}

async function triggerRun(payload, scriptKey, logBoxId) {
    try {
        const res = await fetch(`${API_BASE}/api/run`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) {
            alert(data.error || "Failed to start script.");
            return;
        }
        // Auto-open the relevant step's log drawer so progress is visible
        const box = document.getElementById(logBoxId);
        if (box) {
            box.classList.remove("collapsed");
            if (box.previousElementSibling) box.previousElementSibling.classList.remove("collapsed");
        }
        startLogPolling(scriptKey, logBoxId);
        updateSystemStatus();
    } catch (err) {
        alert("Server error: " + err.message);
    }
}

function mapScriptToLogBox(scriptKey) {
    if (scriptKey === "pipeline") return "log-pipeline";
    if (scriptKey.includes("cleaner") || scriptKey.startsWith("battery_optimizer")) return "log-step1";
    if (scriptKey.startsWith("forecast") || scriptKey === "forecaster_tuning") return "log-step2";
    if (scriptKey.startsWith("mpc_")) return "log-step3";
    if (scriptKey.startsWith("rt_")) return "log-step4";
    if (scriptKey.startsWith("opendss_")) return "log-step5";
    if (scriptKey.startsWith("hil_sim_")) return "log-step6";
    return "log-pipeline";
}

// ============================================================================
// STATUS & LOG POLLING
// ============================================================================

async function updateSystemStatus() {
    try {
        const res = await fetch(`${API_BASE}/api/status`);
        if (!res.ok) throw new Error("Server unreachable");
        const data = await res.json();
        const prev = systemState;
        systemState = data;

        updateTCPBadges(Boolean(data._tcp_online));

        const anyRunning = Object.entries(data).some(([k, v]) => k !== "_tcp_online" && v && v.status === "running");
        const ind = document.getElementById("status-indicator");
        const stxt = document.getElementById("status-text");
        if (ind && stxt) {
            ind.className = `status-indicator ${anyRunning ? "busy" : "online"}`;
            stxt.textContent = anyRunning ? "SYSTEM BUSY" : "SYSTEM ONLINE";
        }

        // Disable primary run buttons while busy
        document.querySelectorAll(".btn-run-prehil, .btn-primary").forEach((b) => {
            b.disabled = anyRunning;
        });

        updatePipelineBanner(data.pipeline, prev.pipeline);
    } catch (err) {
        const ind = document.getElementById("status-indicator");
        const stxt = document.getElementById("status-text");
        if (ind) ind.className = "status-indicator offline";
        if (stxt) stxt.textContent = "DISCONNECTED";
    }
}

function updatePipelineBanner(pState, prevP) {
    if (!pState) return;
    const banner = document.getElementById("pipeline-banner");
    const badge = document.getElementById("pipeline-status-badge");
    const msg = document.getElementById("pipeline-status-msg");
    const fill = document.getElementById("pipeline-fill");
    const pctEl = document.getElementById("pipeline-percentage");
    const warnBox = document.getElementById("pipeline-warning-box");
    const warnTxt = document.getElementById("pipeline-warning-text");

    if (pState.status === "idle") return;
    banner.classList.remove("hidden");

    const steps = pState.steps || [];
    const done = pState.completed_steps || [];
    const pct = pState.status === "success"
        ? 100
        : (steps.length ? Math.round((done.length / steps.length) * 100) : 10);

    badge.className = `status-badge ${pState.status}`;
    badge.textContent = pState.status === "warning" ? "STOPPED (WARNING)" : pState.status.toUpperCase();
    fill.className = `bar-fill ${pState.status}`;
    fill.style.width = `${Math.max(pct, pState.status === "running" ? 12 : pct)}%`;
    pctEl.textContent = `${pct}%`;

    const stageLabels = {
        step1_data: "Step 1: Data Cleaning",
        step1_sizing: "Step 1: Battery Sizing",
        step2_forecast: "Step 2: ML Forecasting",
        step3_mpc: "Step 3: Day-Ahead MPC",
        step4_rt: "Step 4: 4-Layer RT Controller",
        step5_opendss: "Step 5: OpenDSS-G (DSTCP)",
    };

    if (pState.status === "running") {
        msg.textContent = `Running ${stageLabels[pState.current_step] || pState.current_step} (${CASE_META[pState.mode]?.short || pState.mode} | ${pState.date})...`;
        warnBox.classList.add("hidden");
        startLogPolling("pipeline", "log-pipeline");
        highlightRunningPipelineStep(pState.current_step, done);
    } else if (pState.status === "warning") {
        msg.textContent = "Pre-HIL paused before Step 5 (OpenDSS-G TCP Offline).";
        warnTxt.textContent = `⚠️ ${pState.warning_message}`;
        warnBox.classList.remove("hidden");
        stopLogPolling("pipeline");
        highlightRunningPipelineStep(null, done, "step5_opendss");
        if (!prevP || prevP.status === "running") refreshAllMetrics();
    } else if (pState.status === "success") {
        msg.textContent = `Pre-HIL complete for ${CASE_META[pState.mode]?.short || pState.mode} (${pState.date}) — Ready for Step 6 (LabVIEW/Cinergia HIL)!`;
        warnBox.classList.add("hidden");
        stopLogPolling("pipeline");
        if (!prevP || prevP.status === "running") refreshAllMetrics();
    } else if (pState.status === "error") {
        msg.textContent = `Pipeline stopped with error during ${stageLabels[pState.current_step] || pState.current_step}. Open Logs for details.`;
        warnBox.classList.add("hidden");
        stopLogPolling("pipeline");
    }
}

function highlightRunningPipelineStep(currentStageId, completedStages = [], warningStageId = null) {
    const mapStageToNum = {
        step1_data: 1, step1_sizing: 1, step2_forecast: 2,
        step3_mpc: 3, step4_rt: 4, step5_opendss: 5,
    };
    const runningNum = mapStageToNum[currentStageId] || null;
    const warnNum = mapStageToNum[warningStageId] || null;
    const doneNums = new Set(completedStages.map((s) => mapStageToNum[s]));

    for (let i = 1; i <= 6; i++) {
        const btn = document.getElementById(`step-btn-${i}`);
        if (!btn) continue;
        btn.classList.remove("running", "warning", "error");
        if (i === runningNum) btn.classList.add("running");
        else if (i === warnNum) btn.classList.add("warning");
        else if (doneNums.has(i)) btn.classList.add("done");
    }
}

function updateStepperReadiness(ready, tcpOnline) {
    const flags = {
        1: Boolean(ready.sizing),
        2: Boolean(ready.forecast),
        3: Boolean(ready.mpc),
        4: Boolean(ready.rt),
        5: Boolean(ready.opendss),
        6: Boolean(ready.hil_sim),
    };
    for (let i = 1; i <= 6; i++) {
        const btn = document.getElementById(`step-btn-${i}`);
        if (btn && !btn.classList.contains("running") && !btn.classList.contains("warning")) {
            btn.classList.toggle("done", flags[i]);
        }
        if (i < 6) {
            const line = document.getElementById(`flow-${i}-${i + 1}`);
            if (line) line.classList.toggle("done", flags[i]);
        }
    }
}

function startLogPolling(scriptKey, logBoxId) {
    if (activePolls[scriptKey]) return;
    const poll = async () => {
        try {
            const res = await fetch(`${API_BASE}/api/logs?script=${scriptKey}`);
            if (!res.ok) return;
            const data = await res.json();
            const box = document.getElementById(logBoxId);
            if (box) {
                box.querySelector("pre").textContent = data.logs || "";
                box.scrollTop = box.scrollHeight;
            }
            if (data.status !== "running") {
                stopLogPolling(scriptKey);
                updateSystemStatus();
                refreshAllMetrics();
            }
        } catch (e) {
            stopLogPolling(scriptKey);
        }
    };
    poll();
    activePolls[scriptKey] = setInterval(poll, 800);
}

function stopLogPolling(scriptKey) {
    if (activePolls[scriptKey]) {
        clearInterval(activePolls[scriptKey]);
        delete activePolls[scriptKey];
    }
}
