# -*- coding: utf-8 -*-
"""
DSTCP (Software Digital Twin) vs. LabVIEW RT-HIL Comparison Generator
=====================================================================
Compares:
  - Software OpenDSS-G DSTCP : BMS_brain/results_opendss/dstcp_96step_{mode}.csv
  - Hardware LabVIEW RT-HIL  : BMS_brain/results_opendss/hil_labview_96step_{mode}.csv

Visualization Technique (IEEE / Applied Energy Validation Style):
  - Software DSTCP  : Thick semi-transparent solid band (lw=4.5, alpha=0.35)
  - LabVIEW RT-HIL  : Crisp dashed trace + hollow markers riding dead-center inside the band
  - Residual Strip  : Dedicated zoomed (HIL - DSTCP) error subplot directly beneath each panel
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
RESULTS_DSS_DIR = ROOT_DIR / "results_opendss"

CASE_TITLES = {
    "supermarket": "Case 1: Supermarket Facility",
    "ev": "Case 2: Lidl Commercial EV Hub",
    "caltech_ev": "Case 3: Caltech Campus EV Fleet",
}


def _compute_r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-12 else 0.0
    return float(1.0 - ss_res / ss_tot)


def _plot_residual_strip(ax_res, hrs, diff, color, ylabel, unit_fmt="{:.3f}", zero_pad=0.05):
    ax_res.axhline(0.0, color="#334155", lw=0.9, ls="--")
    ax_res.fill_between(hrs, 0.0, diff, color=color, alpha=0.28)
    ax_res.plot(hrs, diff, color=color, lw=1.2)
    max_abs = float(np.max(np.abs(diff))) if len(diff) else 0.0
    lim = max(max_abs * 1.45, zero_pad)
    ax_res.set_ylim(-lim, lim)
    ax_res.set_ylabel(ylabel, fontsize=8, color="#334155")
    ax_res.tick_params(axis="both", labelsize=8)
    ax_res.grid(True, linestyle=":", alpha=0.45)
    ax_res.text(
        0.99, 0.82,
        f"Max |Δ| = {unit_fmt.format(max_abs)}",
        transform=ax_res.transAxes,
        ha="right", va="top", fontsize=7.5, fontweight="bold",
        color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.9),
    )


def generate_dstcp_vs_hil_comparison(mode: str = "supermarket") -> dict:
    dstcp_csv = RESULTS_DSS_DIR / f"dstcp_96step_{mode}.csv"
    hil_csv = RESULTS_DSS_DIR / f"hil_labview_96step_{mode}.csv"

    if not dstcp_csv.exists():
        raise FileNotFoundError(
            f"Software DSTCP results not found ({dstcp_csv.name}). Run Step 5 (OpenDSS-G) for '{mode}' first."
        )
    if not hil_csv.exists():
        raise FileNotFoundError(
            f"LabVIEW HIL results not found ({hil_csv.name}). Run LabVIEW with hil_bms_labview.py for '{mode}' first."
        )

    df_dss = pd.read_csv(dstcp_csv)
    df_hil = pd.read_csv(hil_csv)
    if df_dss.empty or df_hil.empty:
        raise ValueError("One of the CSV files is empty; cannot compute comparison.")

    df_dss = df_dss.drop_duplicates(subset=["step"], keep="last").sort_values("step")
    df_hil = df_hil.drop_duplicates(subset=["step"], keep="last").sort_values("step")
    merged = pd.merge(df_dss, df_hil, on="step", suffixes=("_dss", "_hil"), how="inner")

    if merged.empty:
        raise ValueError("No overlapping time steps between DSTCP CSV and LabVIEW HIL CSV.")

    hrs = merged["hour_dss"].values if "hour_dss" in merged.columns else merged["step"].values * 0.25
    n_steps = int(len(merged))
    mark_every = max(1, n_steps // 24)  # ~24 crisp hollow markers across the 24h axis

    def _mae(col):
        return float(np.mean(np.abs(merged[f"{col}_hil"] - merged[f"{col}_dss"])))

    def _rmse(col):
        return float(np.sqrt(np.mean((merged[f"{col}_hil"] - merged[f"{col}_dss"]) ** 2)))

    def _max_abs(col):
        return float(np.max(np.abs(merged[f"{col}_hil"] - merged[f"{col}_dss"])))

    dstcp_min_pcc = float(merged["P_grid_pcc_kW_dss"].min())
    hil_min_pcc = float(merged["P_grid_pcc_kW_hil"].min())

    metrics = {
        "mode": mode,
        "title": CASE_TITLES.get(mode, mode),
        "compared_steps": n_steps,
        "date_dstcp": str(merged["date_dss"].iloc[0]) if "date_dss" in merged.columns else "",
        "date_hil": str(merged["date_hil"].iloc[0]) if "date_hil" in merged.columns else "",
        "mae_pv_kw": round(_mae("P_PV_dispatched_kW"), 4),
        "rmse_pv_kw": round(_rmse("P_PV_dispatched_kW"), 4),
        "r2_pv": round(_compute_r2(merged["P_PV_dispatched_kW_dss"], merged["P_PV_dispatched_kW_hil"]), 6),
        "mae_bat_kw": round(_mae("P_bat_net_kW"), 4),
        "rmse_bat_kw": round(_rmse("P_bat_net_kW"), 4),
        "r2_bat": round(_compute_r2(merged["P_bat_net_kW_dss"], merged["P_bat_net_kW_hil"]), 6),
        "mae_pcc_kw": round(_mae("P_grid_pcc_kW"), 4),
        "rmse_pcc_kw": round(_rmse("P_grid_pcc_kW"), 4),
        "r2_pcc": round(_compute_r2(merged["P_grid_pcc_kW_dss"], merged["P_grid_pcc_kW_hil"]), 6),
        "mae_soc_pct": round(_mae("SoC_pct"), 4),
        "max_soc_diff_pct": round(_max_abs("SoC_pct"), 4),
        "mae_v_common_pu": round(_mae("V_common_pu"), 6),
        "max_v_common_diff_pu": round(_max_abs("V_common_pu"), 6),
        "dstcp_min_pcc_kw": round(dstcp_min_pcc, 4),
        "hil_min_pcc_kw": round(hil_min_pcc, 4),
        "hil_zero_reinjection_passed": bool(hil_min_pcc >= -0.08),
        "dstcp_grid_kwh": round(float(merged["P_grid_pcc_kW_dss"].clip(lower=0).sum() * 0.25), 2),
        "hil_grid_kwh": round(float(merged["P_grid_pcc_kW_hil"].clip(lower=0).sum() * 0.25), 2),
        "dstcp_curt_kwh": round(float(merged["P_curt_kW_dss"].sum() * 0.25), 2),
        "hil_curt_kwh": round(float(merged["P_curt_kW_hil"].sum() * 0.25), 2),
        "plot_file": f"comparison_dstcp_vs_hil_{mode}.png",
    }

    # --- Build 2x2 Main Panels + Dedicated Zoomed Residual Strips (4x2 GridSpec) ---
    fig = plt.figure(figsize=(15, 11.2), facecolor="white")
    gs = GridSpec(
        4, 2, figure=fig,
        height_ratios=[3.2, 1.05, 3.2, 1.05],
        hspace=0.26, wspace=0.22,
        left=0.065, right=0.935, top=0.915, bottom=0.055,
    )

    fig.suptitle(
        f"{metrics['title']} — Software OpenDSS-G (DSTCP) vs. LabVIEW RT-HIL Validation ({n_steps} Steps | {metrics['date_hil'] or metrics['date_dstcp']})",
        fontsize=13.5, fontweight="bold", color="#0f172a",
    )

    # =========================================================================
    # PANEL 1: PV Dispatch (Thick Blue Band = DSTCP | Dashed Red + Hollow Dots = HIL)
    # =========================================================================
    ax1 = fig.add_subplot(gs[0, 0])
    ax1_r = fig.add_subplot(gs[1, 0], sharex=ax1)

    ax1.plot(hrs, merged["P_PV_avail_clipped_kW_dss"], color="#f59e0b", ls=":", lw=1.4, alpha=0.85, label="PV Available (Uncurtailed)")
    ax1.plot(hrs, merged["P_PV_dispatched_kW_dss"], color="#2563eb", lw=5.0, alpha=0.32, solid_capstyle="round", label="DSTCP Software (Band)")
    ax1.plot(
        hrs, merged["P_PV_dispatched_kW_hil"], color="#dc2626", ls="--", lw=1.5,
        marker="o", markevery=mark_every, markersize=4.6, markerfacecolor="white", markeredgewidth=1.3,
        label="LabVIEW HIL (Dashed + ○)",
    )
    ax1.set_title(f"1. PV Dispatch Overlay (MAE = {metrics['mae_pv_kw']:.3f} kW | R² = {metrics['r2_pv']:.5f})", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Power (kW)")
    ax1.grid(True, linestyle="-.", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.92)
    plt.setp(ax1.get_xticklabels(), visible=False)

    diff_pv = merged["P_PV_dispatched_kW_hil"].values - merged["P_PV_dispatched_kW_dss"].values
    _plot_residual_strip(ax1_r, hrs, diff_pv, "#dc2626", "ΔPV (kW)", "{:.3f} kW", zero_pad=0.10)

    # =========================================================================
    # PANEL 2: Battery Power & SoC (Thick Band + Dashed/Marker Overlay)
    # =========================================================================
    ax2 = fig.add_subplot(gs[0, 1])
    ax2_r = fig.add_subplot(gs[1, 1], sharex=ax2)

    l1, = ax2.plot(hrs, merged["P_bat_net_kW_dss"], color="#0284c7", lw=5.0, alpha=0.32, solid_capstyle="round", label="P_bat DSTCP (Band)")
    l2, = ax2.plot(
        hrs, merged["P_bat_net_kW_hil"], color="#059669", ls="--", lw=1.5,
        marker="o", markevery=mark_every, markersize=4.4, markerfacecolor="white", markeredgewidth=1.3,
        label="P_bat HIL (Dashed + ○)",
    )
    ax2.axhline(0.0, color="#475569", lw=0.8, ls=":")
    ax2.set_ylabel("Battery Power (+Dis / -Chg) [kW]")
    ax2.grid(True, linestyle="-.", alpha=0.4)

    ax2_soc = ax2.twinx()
    l3, = ax2_soc.plot(hrs, merged["SoC_pct_dss"], color="#7c3aed", lw=4.5, alpha=0.28, label="SoC DSTCP (Band)")
    l4, = ax2_soc.plot(
        hrs, merged["SoC_pct_hil"], color="#6d28d9", ls=":", lw=1.6,
        marker="^", markevery=mark_every, markersize=4.2, markerfacecolor="white", markeredgewidth=1.2,
        label="SoC HIL (Dotted + △)",
    )
    ax2_soc.set_ylabel("Battery SoC (%)", color="#6d28d9")
    ax2_soc.set_ylim(10, 100)
    ax2.set_title(
        f"2. Battery Power & SoC (MAE P = {metrics['mae_bat_kw']:.3f} kW | SoC = {metrics['mae_soc_pct']:.3f}%)",
        fontsize=10.5, fontweight="bold",
    )
    ax2_soc.legend(handles=[l1, l2, l3, l4], loc="upper left", fontsize=7.6, framealpha=0.95)
    plt.setp(ax2.get_xticklabels(), visible=False)

    diff_bat = merged["P_bat_net_kW_hil"].values - merged["P_bat_net_kW_dss"].values
    _plot_residual_strip(ax2_r, hrs, diff_bat, "#059669", "ΔP_bat (kW)", "{:.3f} kW", zero_pad=0.10)

    # =========================================================================
    # PANEL 3: Grid PCC Power (Thick Band + Dashed/Marker Overlay)
    # =========================================================================
    ax3 = fig.add_subplot(gs[2, 0])
    ax3_r = fig.add_subplot(gs[3, 0], sharex=ax3)

    ax3.plot(hrs, merged["P_grid_pcc_kW_dss"], color="#1d4ed8", lw=5.2, alpha=0.30, solid_capstyle="round", label="PCC Grid — DSTCP (Band)")
    ax3.plot(
        hrs, merged["P_grid_pcc_kW_hil"], color="#0891b2", ls="--", lw=1.55,
        marker="s", markevery=mark_every, markersize=4.3, markerfacecolor="white", markeredgewidth=1.3,
        label="PCC Grid — LabVIEW HIL (Dashed + □)",
    )
    ax3.axhline(0.0, color="#ef4444", lw=1.0, ls=":", label="Zero Re-Injection Limit (0 kW)")
    ax3.set_title(f"3. Grid PCC Power Overlay (MAE = {metrics['mae_pcc_kw']:.3f} kW | R² = {metrics['r2_pcc']:.5f})", fontsize=10.5, fontweight="bold")
    ax3.set_ylabel("Power (kW)")
    ax3.grid(True, linestyle="-.", alpha=0.4)
    ax3.legend(loc="upper right", fontsize=8, framealpha=0.92)
    plt.setp(ax3.get_xticklabels(), visible=False)

    diff_pcc = merged["P_grid_pcc_kW_hil"].values - merged["P_grid_pcc_kW_dss"].values
    _plot_residual_strip(ax3_r, hrs, diff_pcc, "#0891b2", "ΔPCC (kW)", "{:.3f} kW", zero_pad=0.10)
    ax3_r.set_xlabel("Time (hours)")

    # =========================================================================
    # PANEL 4: Common Bus Voltage (p.u.)
    # =========================================================================
    ax4 = fig.add_subplot(gs[2, 1])
    ax4_r = fig.add_subplot(gs[3, 1], sharex=ax4)

    ax4.plot(hrs, merged["V_common_pu_dss"], color="#2563eb", lw=5.2, alpha=0.30, solid_capstyle="round", label="V_common — DSTCP (Band)")
    ax4.plot(
        hrs, merged["V_common_pu_hil"], color="#dc2626", ls="--", lw=1.55,
        marker="D", markevery=mark_every, markersize=4.2, markerfacecolor="white", markeredgewidth=1.25,
        label="V_common — LabVIEW HIL (Dashed + ◇)",
    )
    ax4.set_title(
        f"4. Common Bus Voltage Overlay (MAE = {metrics['mae_v_common_pu']:.6f} pu)",
        fontsize=10.5, fontweight="bold",
    )
    ax4.set_ylabel("Voltage (p.u.)")
    ax4.grid(True, linestyle="-.", alpha=0.4)
    ax4.legend(loc="lower right", fontsize=8, framealpha=0.92)
    plt.setp(ax4.get_xticklabels(), visible=False)

    diff_v_mp = (merged["V_common_pu_hil"].values - merged["V_common_pu_dss"].values) * 1e3  # milli-pu (10^-3 pu)
    _plot_residual_strip(ax4_r, hrs, diff_v_mp, "#dc2626", "ΔV (m-pu)", "{:.3f} m-pu", zero_pad=0.05)
    ax4_r.set_xlabel("Time (hours)")

    plot_path = RESULTS_DSS_DIR / f"comparison_dstcp_vs_hil_{mode}.png"
    plt.savefig(plot_path, dpi=160)
    plt.close(fig)

    metrics_path = RESULTS_DSS_DIR / f"comparison_metrics_{mode}.json"
    with open(metrics_path, "w", encoding="utf-8") as mf:
        json.dump(metrics, mf, indent=2)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare OpenDSS-G DSTCP vs LabVIEW RT-HIL results")
    parser.add_argument("--mode", default="supermarket", choices=["supermarket", "ev", "caltech_ev"])
    args = parser.parse_args()
    res = generate_dstcp_vs_hil_comparison(args.mode)
    print(json.dumps(res, indent=2))
