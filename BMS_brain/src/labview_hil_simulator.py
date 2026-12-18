# -*- coding: utf-8 -*-
"""
Python Simulation of the LabVIEW RT-HIL Loop (`labview_hil_simulator.py`)
=========================================================================
Mimics the exact LabVIEW For-Loop (k = 0..95) before deploying on the real
Cinergia Grid Emulators & Electronic Load:

  1. init_hil()
  2. For k = 0..95:
       vi_set  = step_rt_get_vi(k)             # Steps 2A + 2B + 2C
       vi_meas = vi_set                        # Step 2D: Simulated LabVIEW loopback (2C -> 2E)
       out     = step_opendss_feedback(*vi_meas) # Step 2E: OpenDSS update + stepIn()
  3. close_hil()

Usage:
  - With OpenDSS-G running (DSTCP port 6345):
      python labview_hil_simulator.py --mode supermarket --source rt
  - Quick offline streamflow test (without OpenDSS-G open):
      python labview_hil_simulator.py --mode supermarket --source rt --no-opendss
  - Optional: inject small hardware tracking noise (e.g. 1.5%) to test robustness:
      python labview_hil_simulator.py --mode supermarket --noise-pct 1.5 --no-opendss
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from hil_simple import (
    init_hil,
    step_rt_get_vi,
    step_opendss_feedback,
    close_hil,
)
from opendss_dstcp_controller import RESULTS_DSS_DIR

CINERGIA_MAX_I_ARMS = 44.0


def simulate_labview_cinergia(vi_set: list, noise_pct: float = 0.0, rng=None) -> list:
    """
    Simulated Step 2D (LabVIEW + Cinergia):
      - When noise_pct == 0.0: exact loopback (output of 2C is directly the input of 2E).
      - When noise_pct > 0.0: simulates slight hardware tracking / DAQ measurement error.
    """
    if noise_pct <= 0.0:
        return list(vi_set)
    sigma = noise_pct / 100.0
    v_a, v_b, v_c, i_a, i_b, i_c = vi_set
    # Tiny voltage ripple (~0.2%) and current tracking error (~noise_pct)
    v_m = [v * (1.0 + rng.normal(0.0, 0.002)) for v in (v_a, v_b, v_c)]
    i_m = [
        max(0.0, i_a * (1.0 + rng.normal(0.0, sigma))),
        max(0.0, i_b * (1.0 + rng.normal(0.0, sigma))),
        i_c * (1.0 + rng.normal(0.0, sigma)),
    ]
    return [round(x, 4) for x in (v_m + i_m)]


def run_labview_simulation(
    mode: str = "supermarket",
    source: str = "rt",
    start_date: str = "",
    use_opendss: bool = True,
    noise_pct: float = 0.0,
    save_plot: bool = True,
):
    rng = np.random.default_rng(42)

    print("=" * 78)
    print(f" LabVIEW RT-HIL Streamflow Simulator | Mode: {mode.upper()} | Control: {source.upper()}")
    print(f" Loopback: 2C -> 2E (Hardware Noise: {noise_pct:.1f}%) | OpenDSS-G: {'LIVE DSTCP' if use_opendss else 'OFFLINE'}")
    print("=" * 78)

    # PHASE 1: Equivalent to LabVIEW Open Python Session + init_hil() before For-Loop
    dss_on, nom_kw, bat_kw, bat_kwh = init_hil(
        mode=mode, source=source, start_date=start_date, use_opendss=use_opendss
    )
    print(f"  [Init OK] OpenDSS Online={bool(dss_on)} | Load Nom={nom_kw:.1f} kW | BESS={bat_kw:.2f} kW / {bat_kwh:.2f} kWh\n")

    # PHASE 2: Equivalent to LabVIEW For-Loop (N = 96 steps, 15 min each = 24 hours)
    for k in range(96):
        # Steps 2A + 2B + 2C: Sense -> 4-Layer RT -> [V_A, V_B, V_C, I_A, I_B, I_C]
        vi_set = step_rt_get_vi(k)

        # Step 2D: Simulated LabVIEW + Cinergia (direct 2C -> 2E loopback)
        vi_meas = simulate_labview_cinergia(vi_set, noise_pct=noise_pct, rng=rng)

        # Step 2E: Send measured [V, I] to OpenDSS-G & call stepIn()
        p_pcc, v_com, soc_pct = step_opendss_feedback(*vi_meas)

        if k % 8 == 0 or k == 95:
            hh, mm = (k * 15) // 60, (k * 15) % 60
            print(
                f"  k={k:02d} [{hh:02d}:{mm:02d}] | "
                f"I_A(PV)={vi_set[3]:6.1f} A | I_B(Ld)={vi_set[4]:6.1f} A | I_C(Bat)={vi_set[5]:+6.1f} A | "
                f"PCC={p_pcc:+6.2f} kW | SoC={soc_pct:5.1f}% | V_com={v_com:.4f} pu"
            )

    # PHASE 3: Equivalent to LabVIEW close_hil() + Close Python Session
    csv_path = close_hil()
    df = pd.read_csv(csv_path)

    max_i_a = float(df["I_A_set"].abs().max())
    max_i_b = float(df["I_B_set"].abs().max())
    max_i_c = float(df["I_C_set"].abs().max())
    max_i_all = max(max_i_a, max_i_b, max_i_c)
    rec_scale = (CINERGIA_MAX_I_ARMS * 0.90) / max_i_all if max_i_all > 0 else 1.0
    min_pcc = float(df["P_grid_pcc_kW"].min())

    print("\n" + "=" * 78)
    print(f" 96-STEP STREAMFLOW VERIFICATION SUMMARY ({mode.upper()})")
    print("=" * 78)
    print(f"  Peak Grid Currents (Unscaled) : I_A(PV)={max_i_a:.1f} A | I_B(Load)={max_i_b:.1f} A | |I_C(Bat)|={max_i_c:.1f} A")
    print(f"  Recommended LabVIEW Scale K_I : <= {rec_scale:.4f} (keeps peak <= {0.90*CINERGIA_MAX_I_ARMS:.1f} A < 44 A limit)")
    print(f"  Zero Re-Injection Check       : Min PCC = {min_pcc:.4f} kW [{'PASSED' if min_pcc >= -0.05 else 'VIOLATED'}]")
    print(f"  Total Grid Imported Energy    : {(df['P_grid_pcc_kW'].clip(lower=0).sum() * 0.25):.2f} kWh")
    print(f"  Total Curtailed PV Energy     : {(df['P_curt_kW'].sum() * 0.25):.2f} kWh")
    print(f"  Final Battery SoC (k=95)      : {df['SoC_pct'].iloc[-1]:.2f}%")
    print(f"  Saved CSV                     : {csv_path}")

    if save_plot:
        plot_path = RESULTS_DSS_DIR / f"hil_sim_96step_{mode}.png"
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        hrs = df["hour"].to_numpy(dtype=float)
        arr = lambda col: df[col].to_numpy(dtype=float)

        ax1.plot(hrs, arr("I_A_set"), color="#f59e0b", lw=1.8, label="Phase A: PV Current I_A (A)")
        ax1.plot(hrs, arr("I_B_set"), color="#10b981", lw=1.8, label="Phase B: Load Current I_B (A)")
        ax1.plot(hrs, arr("I_C_set"), color="#6366f1", lw=1.8, label="Phase C: Battery Signed I_C (+Dis / -Chg) (A)")
        ax1.axhline(0, color="black", lw=0.7, ls=":")
        ax1.set_title(f"Simulated LabVIEW RT-HIL Streamflow — {mode.upper()} (96 Steps = 24h)")
        ax1.set_ylabel("Per-Phase Current (A_rms)")
        ax1.grid(True, alpha=0.4)
        ax1.legend(loc="upper right", fontsize=8)

        ax2.plot(hrs, arr("P_PV_avail_kW"), color="#fbbf24", ls="--", lw=1.2, label="PV Available (kW)")
        ax2.plot(hrs, arr("P_PV_dispatched_kW"), color="#ef4444", lw=1.6, label="PV Dispatched (kW)")
        ax2.plot(hrs, arr("P_load_kW"), color="#10b981", lw=1.6, label="Load (kW)")
        ax2.plot(hrs, arr("P_bat_net_kW"), color="#6366f1", lw=1.6, label="Battery (+Dis / -Chg) (kW)")
        ax2.plot(hrs, arr("P_grid_pcc_kW"), color="#1d4ed8", ls="-.", lw=1.5, label="Grid PCC (>= 0 kW)")
        ax2.axhline(0, color="black", lw=0.7, ls=":")
        ax2.set_ylabel("3-Phase Power (kW)")
        ax2.grid(True, alpha=0.4)
        ax2.legend(loc="upper right", fontsize=8)

        ax3.plot(hrs, arr("SoC_pct"), color="#7c3aed", lw=1.8, label="Battery SoC (%)")
        ax3.axhline(20, color="gray", ls="--", lw=0.9)
        ax3.axhline(90, color="gray", ls="--", lw=0.9)
        ax3.set_ylabel("SoC (%)")
        ax3.set_xlabel("Time (hours)")
        ax3.set_ylim(10, 100)
        ax3.grid(True, alpha=0.4)
        ax3.legend(loc="upper right", fontsize=8)

        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"  Saved Verification Plot       : {plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate the LabVIEW RT-HIL 96-step loop in Python")
    parser.add_argument("--mode", default="supermarket", choices=["supermarket", "ev", "caltech_ev"])
    parser.add_argument("--source", default="rt", choices=["rt", "mpc"])
    parser.add_argument("--start-date", default="")
    parser.add_argument("--no-opendss", action="store_true", help="Test offline without OpenDSS-G TCP open")
    parser.add_argument("--noise-pct", type=float, default=0.0, help="Optional simulated hardware noise (%)")
    args = parser.parse_args()

    run_labview_simulation(
        mode=args.mode,
        source=args.source,
        start_date=args.start_date,
        use_opendss=not args.no_opendss,
        noise_pct=args.noise_pct,
    )
