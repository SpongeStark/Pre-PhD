"""
Real-Time (RT) Secondary Microgrid Controller
==============================================
Implements real-time closed-loop secondary power compensation between consecutive
MPC execution steps over a unified 24-hour (96-step, 15-minute interval) horizon.

Hierarchical 4-Layer Control Architecture:
  1. Layer 1: Error Tolerance Deadband (epsilon_tol = 0.5 kW)
  2. Layer 2: 3-State History Filtering (w = [0.5, 0.3, 0.2]) & Anti-Chattering Persistence
  3. Layer 3: Physical Headroom Allocation (Delta P_dis_avail, Delta P_ch_avail, Delta P_grid, P_curt)
  4. Layer 4: Physical Inverter Ramp-Rate Limiting (|Delta P_bat| <= Delta P_ramp_max)

Guarantees:
  - Strict zero grid re-injection constraint (P_grid >= 0)
  - Battery capacity and inverter rating bounds (P_B_max, SoC_min, SoC_max)
  - DC bus power balance satisfaction (Residual Mismatch == 0 kW at every 15-min step)
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

# Project imports
SRC_DIR = Path(__file__).parent.resolve()
ROOT_DIR = SRC_DIR.parent.resolve()
DATA_DIR = ROOT_DIR / "data"
RESULTS_RT_DIR = ROOT_DIR / "results_rt"
RESULTS_RT_DIR.mkdir(parents=True, exist_ok=True)


class RealTimeStepCompensator:
    """
    Stateful 4-Layer Real-Time Secondary Controller that can be executed step-by-step
    either in standalone simulation (`run_rt_compensation`) or inside the live
    OpenDSS-G DSTCP closed-loop Digital Twin (`opendss_dstcp_controller.py`).
    """

    def __init__(
        self,
        sizing_params: dict,
        dt: float = 0.25,
        soc_init: float = 0.50,
        epsilon_tol: float = 0.50,
        ramp_limit_fraction: float = 1.00,
        initial_p_bat: float = 0.0
    ):
        self.E_B_max = float(sizing_params["E_B_max"])
        self.P_B_max = float(sizing_params["P_B_max"])
        self.dt = float(dt)
        self.epsilon_tol = float(epsilon_tol)
        self.ramp_limit_fraction = float(ramp_limit_fraction)
        self.delta_P_ramp_max = self.ramp_limit_fraction * self.P_B_max

        # Technical efficiencies
        self.eta_pvinverter = 0.99
        self.eta_mppt = 0.99
        self.eta_acdc = 0.99
        self.eta_dcac = 0.99
        self.eta_c = 0.95
        self.eta_d = 0.95

        self.SoC_min = 0.20
        self.SoC_max = 0.90

        # Stateful history across 15-min steps
        self.current_e_b = soc_init * self.E_B_max
        self.p_bat_prev = float(initial_p_bat)
        self.err_history = []

    def compute_step(
        self,
        k: int,
        pv_meas_kw: float,
        load_meas_kw: float,
        pv_fcast_kw: float,
        load_fcast_kw: float,
        sch_ch_kw: float,
        sch_dis_kw: float,
        sch_grid_kw: float = 0.0,
        current_eb_kwh: float = None
    ) -> dict:
        """
        Computes the 4-layer real-time secondary control response for a single 15-min step `k`
        given physical PV/Load measurements (`pv_meas_kw`, `load_meas_kw`) and the MPC
        day-ahead schedule (`pv_fcast_kw`, `load_fcast_kw`, `sch_ch_kw`, `sch_dis_kw`).
        """
        if current_eb_kwh is not None:
            self.current_e_b = float(np.clip(
                current_eb_kwh,
                self.SoC_min * self.E_B_max,
                self.SoC_max * self.E_B_max
            ))

        e_b_start = self.current_e_b
        soc_start = e_b_start / self.E_B_max if self.E_B_max > 0 else 0.50

        # 1. Physical Measurements and Forecast Deviations
        delta_pv = float(pv_meas_kw) - float(pv_fcast_kw)
        delta_load = float(load_meas_kw) - float(load_fcast_kw)

        # Net instantaneous DC Bus Mismatch:
        # P_Error(k) = (Delta P_PV * eta_mppt) - (Delta P_load / eta_dcac)
        err_raw = (delta_pv * self.eta_mppt) - (delta_load / self.eta_dcac)
        self.err_history.append(err_raw)

        # 2. Scenario Classification
        if err_raw < -self.epsilon_tol:
            if delta_pv < 0 and delta_load > 0:
                scen = "Deficit Case 1 (Double Deficit)"
            elif delta_pv < 0 and delta_load <= 0:
                scen = "Deficit Case 2 (Solar Drop Dominates)"
            else:
                scen = "Deficit Case 3 (Load Surge Dominates)"
        elif err_raw > self.epsilon_tol:
            if delta_pv > 0 and delta_load < 0:
                scen = "Surplus Case 1 (Double Surplus)"
            elif delta_pv <= 0 and delta_load < 0:
                scen = "Surplus Case 2 (Load Drop Dominates)"
            else:
                scen = "Surplus Case 3 (Solar Gain Dominates)"
        else:
            scen = "Deadband Balanced"

        # 3. Layer 2: 3-State History Filtering
        n_hist = len(self.err_history)
        if n_hist == 1:
            err_filt = err_raw
        elif n_hist == 2:
            err_filt = (0.5 * err_raw + 0.3 * self.err_history[-2]) / 0.8
        else:
            err_filt = 0.5 * err_raw + 0.3 * self.err_history[-2] + 0.2 * self.err_history[-3]

        # 4. Layer 1: Deadband Thresholding
        comp_error = 0.0 if abs(err_filt) <= self.epsilon_tol else err_filt

        # 5. Layer 3: Merit-Order Energy Hierarchy & Physical Headroom Allocation
        pv_gen_dc = (float(pv_meas_kw) / self.eta_pvinverter) * self.eta_mppt
        load_dem_dc = float(load_meas_kw) / self.eta_dcac
        p_phys_net = pv_gen_dc - load_dem_dc  # > 0: physical excess solar, <= 0: physical deficit
        net_load_dc = max(0.0, load_dem_dc - pv_gen_dc)

        avail_dis_energy = max(0.0, ((e_b_start - self.SoC_min * self.E_B_max) / self.dt) * self.eta_d)
        avail_ch_energy = max(0.0, ((self.SoC_max * self.E_B_max - e_b_start) / (self.dt * self.eta_c)))

        if p_phys_net > 0.0:
            # === PHYSICAL EXCESS SOLAR REGIME (PV_meas > Load_meas on DC Bus) ===
            # Whenever physical solar exceeds physical load, never discharge the battery
            # and always absorb the physical solar surplus up to P_B_max and SoC_max
            # (even if PV_meas < PV_forecast made comp_error negative).
            target_dis = 0.0
            avail_ch = max(0.0, min(self.P_B_max, avail_ch_energy))
            target_ch = min(p_phys_net, avail_ch)

        elif comp_error < -self.epsilon_tol:
            # === DEFICIT REGIME (No excess solar, and missing generation or demand surge) ===
            p_deficit = abs(comp_error)

            # Merit Order Step 1: Immediately cancel/reduce scheduled battery charging
            if sch_ch_kw > 0.0:
                cancelled_ch = min(p_deficit, sch_ch_kw)
                target_ch = sch_ch_kw - cancelled_ch
                p_deficit_rem = p_deficit - cancelled_ch
            else:
                target_ch = 0.0
                p_deficit_rem = p_deficit

            # Merit Order Step 2: Discharge battery to cover remaining deficit (up to net uncovered load)
            avail_dis = max(0.0, min(
                self.P_B_max - sch_dis_kw,
                avail_dis_energy,
                net_load_dc - sch_dis_kw
            ))
            delta_dis = min(p_deficit_rem, avail_dis)
            target_dis = min(sch_dis_kw + delta_dis, net_load_dc)

        elif comp_error > self.epsilon_tol:
            # === SURPLUS REGIME (Load drop when PV <= Load; preserve low-price scheduled charging) ===
            p_surplus = comp_error
            if sch_dis_kw > 0.0:
                reduced_dis = min(p_surplus, sch_dis_kw)
                target_dis = min(sch_dis_kw - reduced_dis, net_load_dc)
            else:
                target_dis = 0.0
            target_ch = min(sch_ch_kw, avail_ch_energy)

        else:
            # === DEADBAND BALANCED REGIME (|comp_error| <= epsilon_tol and PV <= Load) ===
            target_dis = min(sch_dis_kw, avail_dis_energy, net_load_dc)
            target_ch = min(sch_ch_kw, avail_ch_energy)

        # 6. Layer 4: Inverter Ramp-Rate Limiting on net battery power
        target_p_bat = target_dis - target_ch
        clamped_p_bat = float(np.clip(
            target_p_bat,
            self.p_bat_prev - self.delta_P_ramp_max,
            self.p_bat_prev + self.delta_P_ramp_max
        ))

        if clamped_p_bat >= 0.0:
            act_dis = min(clamped_p_bat, avail_dis_energy, net_load_dc)
            act_ch = 0.0
        else:
            act_dis = 0.0
            act_ch = min(-clamped_p_bat, avail_ch_energy)

        # Exact DC Bus Power Balance:
        p_net_needed = load_dem_dc + act_ch - act_dis - pv_gen_dc
        if p_net_needed > 0.0:
            act_grid = p_net_needed / self.eta_acdc
            act_curt = 0.0
        else:
            act_grid = 0.0
            act_curt = -p_net_needed

        # Update battery energy state for next interval
        self.current_e_b = float(np.clip(
            e_b_start + (act_ch * self.eta_c - act_dis / self.eta_d) * self.dt,
            self.SoC_min * self.E_B_max,
            self.SoC_max * self.E_B_max
        ))
        self.p_bat_prev = act_dis - act_ch
        soc_end = self.current_e_b / self.E_B_max if self.E_B_max > 0 else 0.50

        return {
            "act_ch_kw": float(act_ch),
            "act_dis_kw": float(act_dis),
            "act_grid_kw": float(act_grid),
            "act_curt_kw": float(act_curt),
            "err_raw_kw": float(err_raw),
            "err_filt_kw": float(err_filt),
            "scenario": scen,
            "e_b_start_kwh": float(e_b_start),
            "soc_start": float(soc_start),
            "e_b_end_kwh": float(self.current_e_b),
            "soc_end": float(soc_end),
        }


def run_rt_compensation(
    mode: str,
    time_index: pd.DatetimeIndex,
    pv_forecast: np.ndarray,
    pv_actual: np.ndarray,
    load_forecast: np.ndarray,
    load_actual: np.ndarray,
    tariffs: np.ndarray,
    dispatch_mpc_df: pd.DataFrame,
    sizing_params: dict,
    dt: float = 0.25,
    soc_init: float = 0.50,
    epsilon_tol: float = 0.50,
    ramp_limit_fraction: float = 1.00,
    start_date: str = ""
):
    """
    Simulates real-time closed-loop secondary control step-by-step across all N_p intervals.
    """
    N_p = len(pv_forecast)
    E_B_max = float(sizing_params["E_B_max"])
    P_B_max = float(sizing_params["P_B_max"])

    # Technical efficiencies
    eta_pvinverter = 0.99
    eta_mppt = 0.99
    eta_acdc = 0.99
    eta_dcac = 0.99

    delta_P_ramp_max = ramp_limit_fraction * P_B_max

    # Degradation Cost Model parameters
    C_0 = 500.0 * E_B_max + 100.0 * P_B_max
    CF_max = 0.20
    alpha = 0.05
    beta = 0.01

    # Scheduled MPC Setpoints
    p_grid_sch = dispatch_mpc_df["P_grid_sch_kW"].values
    p_ch_sch = dispatch_mpc_df["P_ch_sch_kW"].values
    p_dis_sch = dispatch_mpc_df["P_dis_sch_kW"].values
    soc_sch = dispatch_mpc_df["SoC_sch"].values
    e_b_sch = dispatch_mpc_df["E_B_sch_kWh"].values

    # Real-Time Trajectory Containers
    p_grid_rt = np.zeros(N_p)
    p_ch_rt = np.zeros(N_p)
    p_dis_rt = np.zeros(N_p)
    p_curt_rt = np.zeros(N_p)
    e_b_rt = np.zeros(N_p)
    soc_rt = np.zeros(N_p)

    p_error_raw = np.zeros(N_p)
    p_error_filtered = np.zeros(N_p)
    scenario_tags = []

    compensator = RealTimeStepCompensator(
        sizing_params=sizing_params,
        dt=dt,
        soc_init=soc_init,
        epsilon_tol=epsilon_tol,
        ramp_limit_fraction=ramp_limit_fraction,
        initial_p_bat=float(p_dis_sch[0] - p_ch_sch[0])
    )

    print(f"\n--- Executing RT Secondary Controller Simulation ({N_p} steps = {N_p*dt:.0f}h, Mode: {mode.upper()}) ---")
    print(f"  Battery Sizing : Capacity={E_B_max:.2f} kWh, Rated Power={P_B_max:.2f} kW")
    print(f"  Ramp Limit     : {delta_P_ramp_max:.2f} kW / 15-min ({ramp_limit_fraction*100:.0f}% of P_B_max)")
    print(f"  Error Deadband : +/- {epsilon_tol:.2f} kW")

    for k in range(N_p):
        step_out = compensator.compute_step(
            k=k,
            pv_meas_kw=pv_actual[k],
            load_meas_kw=load_actual[k],
            pv_fcast_kw=pv_forecast[k],
            load_fcast_kw=load_forecast[k],
            sch_ch_kw=p_ch_sch[k],
            sch_dis_kw=p_dis_sch[k],
            sch_grid_kw=p_grid_sch[k]
        )

        p_grid_rt[k] = step_out["act_grid_kw"]
        p_ch_rt[k] = step_out["act_ch_kw"]
        p_dis_rt[k] = step_out["act_dis_kw"]
        p_curt_rt[k] = step_out["act_curt_kw"]
        e_b_rt[k] = step_out["e_b_start_kwh"]
        soc_rt[k] = step_out["soc_start"]
        p_error_raw[k] = step_out["err_raw_kw"]
        p_error_filtered[k] = step_out["err_filt_kw"]
        scenario_tags.append(step_out["scenario"])

    # 6. Physical DC Bus Balance Validation
    inflows = (pv_actual / eta_pvinverter) * eta_mppt + p_grid_rt * eta_acdc + p_dis_rt
    outflows = (load_actual / eta_dcac) + p_ch_rt + p_curt_rt
    residual_mismatch = inflows - outflows
    max_res_error = np.max(np.abs(residual_mismatch))
    mean_res_error = np.mean(np.abs(residual_mismatch))

    print(f"\nPhysical DC Bus Balance Verification:")
    print(f"  Max Residual DC Mismatch  : {max_res_error:.8f} kW")
    print(f"  Mean Residual DC Mismatch : {mean_res_error:.8f} kW")
    print(f"  Status: {'PERFECT BALANCE [PASSED]' if max_res_error < 1e-4 else 'WARNING: Balance Drift'}")

    # 7. Degradation and Economic Comparison (MPC vs. RT)
    mpc_grid_cost = float(np.sum(p_grid_sch * dt * tariffs))
    c_soc_mpc = np.array([C_0 * (alpha * soc_sch[k] - beta) / (CF_max * 15.0 * 8760.0) * dt for k in range(N_p)])
    delta_L_mpc = (p_dis_sch * dt) / E_B_max
    n_tot_mpc = (1.06 * (delta_L_mpc**4) - 2.80 * (delta_L_mpc**3) + 2.66 * (delta_L_mpc**2) - 1.07 * delta_L_mpc + 0.17) * 1e5
    c_dod_mpc = np.array([C_0 * (delta_L_mpc[k] / n_tot_mpc[k]) for k in range(N_p)])
    mpc_deg_cost = float(np.sum(c_soc_mpc + c_dod_mpc))

    # RT Actual Costs
    rt_grid_cost = float(np.sum(p_grid_rt * dt * tariffs))
    c_soc_rt = np.array([C_0 * (alpha * soc_rt[k] - beta) / (CF_max * 15.0 * 8760.0) * dt for k in range(N_p)])
    delta_L_rt = (p_dis_rt * dt) / E_B_max
    n_tot_rt = (1.06 * (delta_L_rt**4) - 2.80 * (delta_L_rt**3) + 2.66 * (delta_L_rt**2) - 1.07 * delta_L_rt + 0.17) * 1e5
    c_dod_rt = np.array([C_0 * (delta_L_rt[k] / n_tot_rt[k]) for k in range(N_p)])
    rt_soc_cost = float(np.sum(c_soc_rt))
    rt_dod_cost = float(np.sum(c_dod_rt))
    rt_deg_cost = rt_soc_cost + rt_dod_cost

    rt_curt_kwh = float(np.sum(p_curt_rt * dt))
    rt_grid_kwh = float(np.sum(p_grid_rt * dt))
    rt_dis_kwh = float(np.sum(p_dis_rt * dt))
    rt_ch_kwh = float(np.sum(p_ch_rt * dt))

    # Realized Savings & PV Utilization vs. Actual PV-Only Baseline (No Battery / No MPC, zero re-injection)
    pv_act_dc = (pv_actual / eta_pvinverter) * eta_mppt
    load_act_dc = load_actual / eta_dcac
    pv_avail_kwh = float(np.sum(pv_act_dc * dt))
    pv_utilization_pct = (max(0.0, pv_avail_kwh - rt_curt_kwh) / pv_avail_kwh * 100.0) if pv_avail_kwh > 1e-6 else 100.0

    p_grid_no_bat_act = np.maximum(0.0, load_act_dc - pv_act_dc) / eta_acdc
    baseline_act_grid_kwh = float(np.sum(p_grid_no_bat_act * dt))
    baseline_act_grid_cost = float(np.sum(p_grid_no_bat_act * dt * tariffs))
    realized_energy_saved_kwh = baseline_act_grid_kwh - rt_grid_kwh
    realized_energy_saved_pct = (realized_energy_saved_kwh / baseline_act_grid_kwh * 100.0) if baseline_act_grid_kwh > 1e-6 else 0.0
    realized_net_cost_saved_eur = baseline_act_grid_cost - (rt_grid_cost + rt_deg_cost)
    realized_net_cost_saved_pct = (realized_net_cost_saved_eur / baseline_act_grid_cost * 100.0) if baseline_act_grid_cost > 1e-6 else 0.0

    # Build complete timeseries dataframe
    rt_df = pd.DataFrame({
        "timestamp": time_index.strftime("%Y-%m-%d %H:%M:%S"),
        "tariff_eur_kwh": tariffs,
        "P_PV_forecast_kW": pv_forecast,
        "P_PV_actual_kW": pv_actual,
        "P_load_forecast_kW": load_forecast,
        "P_load_actual_kW": load_actual,
        "P_Error_raw_kW": p_error_raw,
        "P_Error_filtered_kW": p_error_filtered,
        "scenario": scenario_tags,
        "P_grid_sch_kW": p_grid_sch,
        "P_grid_rt_kW": p_grid_rt,
        "P_ch_sch_kW": p_ch_sch,
        "P_ch_rt_kW": p_ch_rt,
        "P_dis_sch_kW": p_dis_sch,
        "P_dis_rt_kW": p_dis_rt,
        "E_B_sch_kWh": e_b_sch,
        "E_B_rt_kWh": e_b_rt,
        "SoC_sch": soc_sch,
        "SoC_rt": soc_rt,
        "P_curt_rt_kW": p_curt_rt,
        "residual_mismatch_kW": residual_mismatch
    })

    # Statistical case counts
    case_counts = pd.Series(scenario_tags).value_counts().to_dict()
    deficit_count = int(np.sum(p_error_filtered < -epsilon_tol))
    surplus_count = int(np.sum(p_error_filtered > epsilon_tol))
    deadband_count = N_p - deficit_count - surplus_count

    summary = {
        "mode": mode,
        "name": sizing_params["name"],
        "date": start_date,
        "horizon_steps": N_p,
        "horizon_hours": N_p * dt,
        "deadband_kw": epsilon_tol,
        "ramp_limit_kw_per_step": round(delta_P_ramp_max, 2),
        "scheduled_mpc": {
            "grid_energy_kwh": round(float(np.sum(p_grid_sch * dt)), 2),
            "grid_cost_eur": round(mpc_grid_cost, 2),
            "battery_discharged_kwh": round(float(np.sum(p_dis_sch * dt)), 2),
            "battery_charged_kwh": round(float(np.sum(p_ch_sch * dt)), 2),
            "degradation_cost_eur": round(mpc_deg_cost, 4),
            "total_cost_eur": round(mpc_grid_cost + mpc_deg_cost, 2),
            "final_soc": round(float(soc_sch[-1]), 4)
        },
        "real_time_actual": {
            "grid_energy_kwh": round(rt_grid_kwh, 2),
            "grid_cost_eur": round(rt_grid_cost, 2),
            "battery_discharged_kwh": round(rt_dis_kwh, 2),
            "battery_charged_kwh": round(rt_ch_kwh, 2),
            "calendar_aging_cost_eur": round(rt_soc_cost, 4),
            "cyclic_wear_cost_eur": round(rt_dod_cost, 4),
            "degradation_cost_eur": round(rt_deg_cost, 4),
            "total_cost_eur": round(rt_grid_cost + rt_deg_cost, 2),
            "curtailed_solar_kwh": round(rt_curt_kwh, 2),
            "pv_available_kwh": round(pv_avail_kwh, 2),
            "pv_utilization_pct": round(pv_utilization_pct, 1),
            "final_soc": round(float(soc_rt[-1]), 4),
            "baseline_grid_energy_kwh": round(baseline_act_grid_kwh, 2),
            "baseline_grid_cost_eur": round(baseline_act_grid_cost, 2),
            "energy_saved_kwh": round(realized_energy_saved_kwh, 2),
            "energy_saved_pct": round(realized_energy_saved_pct, 1),
            "net_cost_saved_eur": round(realized_net_cost_saved_eur, 2),
            "net_cost_saved_pct": round(realized_net_cost_saved_pct, 1)
        },
        "comparison_delta": {
            "grid_cost_delta_eur": round(rt_grid_cost - mpc_grid_cost, 2),
            "degradation_delta_eur": round(rt_deg_cost - mpc_deg_cost, 4),
            "total_cost_delta_eur": round((rt_grid_cost + rt_deg_cost) - (mpc_grid_cost + mpc_deg_cost), 2),
            "peak_grid_power_sch_kw": round(float(np.max(p_grid_sch)), 2),
            "peak_grid_power_rt_kw": round(float(np.max(p_grid_rt)), 2)
        },
        "mismatch_categorization": {
            "mean_error_raw_kw": round(float(np.mean(p_error_raw)), 2),
            "mae_error_raw_kw": round(float(np.mean(np.abs(p_error_raw))), 2),
            "mean_error_filtered_kw": round(float(np.mean(p_error_filtered)), 2),
            "deficit_intervals": deficit_count,
            "surplus_intervals": surplus_count,
            "deadband_intervals": deadband_count,
            "case_distribution": case_counts
        },
        "dc_bus_balance": {
            "max_residual_mismatch_kw": round(float(max_res_error), 6),
            "mean_residual_mismatch_kw": round(float(mean_res_error), 6),
            "perfect_balance": bool(max_res_error < 1e-4)
        }
    }

    return rt_df, summary


def plot_rt_results(mode: str, time_index: pd.DatetimeIndex, rt_df: pd.DataFrame, sizing: dict, summary: dict, save_path: Path):
    """
    Generates a clean 4-panel Real-Time Secondary Control visualization:
      [A] PV & Load Profiles (Actual vs. Day-Ahead Forecast)
      [B] Battery Power Dispatch (+Discharge / -Charge: RT Actual vs. MPC Planned)
      [C] Battery State of Charge (%: RT Actual vs. MPC Planned)
      [D] Grid Import (+) & PV Curtailment (-): RT Actual vs. MPC Planned
    """
    case_titles = {
        "supermarket": "Supermarket Facility",
        "ev": "Lidl Commercial EV",
        "caltech_ev": "Caltech Campus EV",
    }
    case_label = case_titles.get(mode, sizing.get("name", mode))
    date_str = summary.get("date", "")
    date_lbl = f" ({date_str})" if date_str else ""

    hours = np.arange(len(time_index)) / 4.0  # 0 to 23.75 hours

    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(
        4, 1, figsize=(15, 13.4), sharex=True,
        gridspec_kw={'height_ratios': [1.85, 1.35, 1.35, 1.55], 'hspace': 0.36}
    )
    fig.patch.set_facecolor("#ffffff")
    for ax in (ax1, ax2, ax3, ax4):
        ax.set_facecolor("#ffffff")
        ax.grid(True, linestyle=":", alpha=0.55, color="#cbd5e1")
        ax.tick_params(colors="#1e293b", labelsize=9.5)
        for spine in ax.spines.values():
            spine.set_color("#94a3b8")

    # Helper to draw continuous solid outline enclosing active (> eps) regions down to 0
    def _enclose_mask(arr, eps=1e-3):
        active = arr > eps
        padded = np.pad(active, (1, 1), mode="constant", constant_values=False)
        return active | padded[:-2] | padded[2:]

    # Consistent RT vs. MPC palette across all comparison panels
    MPC_COLOR = "#64748b"   # Muted slate dashed = MPC Planned
    RT_COLOR = "#0284c7"    # Bold deep blue/teal solid = RT Actual

    # ---------------- PANEL [A]: PV & LOAD (+kW, WARM AMBER PV VS. COOL INDIGO LOAD) ----------------
    pv_act = rt_df["P_PV_actual_kW"].values
    pv_f = rt_df["P_PV_forecast_kW"].values
    ld_act = rt_df["P_load_actual_kW"].values
    ld_f = rt_df["P_load_forecast_kW"].values

    # PV Generation (Warm Amber/Orange family)
    ax1.plot(hours, pv_act, color="#f59e0b", linewidth=2.0, label="PV Actual", zorder=3)
    ax1.plot(hours, pv_f, color="#c2410c", linestyle="--", linewidth=2.0, label="PV Forecast", zorder=5)

    # Load Demand (Cool Navy/Indigo family — opposite hue from PV)
    ax1.plot(hours, ld_act, color="#1e3a8a", linewidth=2.1, label="Load Actual", zorder=4)
    ax1.plot(hours, ld_f, color="#6366f1", linestyle="-.", linewidth=2.0, label="Load Forecast", zorder=6)

    max_p1 = max(float(np.max(pv_act)), float(np.max(pv_f)), float(np.max(ld_act)), float(np.max(ld_f)), 1.0)
    ax1.set_ylim(-max_p1 * 0.03, max_p1 * 1.12)
    ax1.set_ylabel("Power (kW)", color="#0f172a", fontsize=10.5, fontweight="bold")
    ax1.set_title(
        f"[A] RT Secondary Control — {case_label}{date_lbl}",
        color="#0f172a", fontsize=12.5, fontweight="bold", pad=26
    )
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=9.5)

    # ---------------- PANEL [B]: BATTERY POWER DISPATCH ----------------
    p_bat_sch = (rt_df["P_dis_sch_kW"] - rt_df["P_ch_sch_kW"]).values
    p_bat_rt = (rt_df["P_dis_rt_kW"] - rt_df["P_ch_rt_kW"]).values
    p_b_max = float(sizing["P_B_max"])

    LIMIT_COLOR = "#dc2626"
    ax2.axhline(0.0, color="#64748b", linewidth=0.85, zorder=1)
    ax2.axhline(p_b_max, color=LIMIT_COLOR, linestyle="--", linewidth=1.15, alpha=0.80, label="Inverter Limits (±P_B,max)", zorder=2)
    ax2.axhline(-p_b_max, color=LIMIT_COLOR, linestyle="--", linewidth=1.15, alpha=0.80, zorder=2)
    ax2.plot(hours, p_bat_sch, color=MPC_COLOR, linestyle="--", linewidth=1.6, label="MPC Planned", zorder=3)
    ax2.plot(hours, p_bat_rt, color=RT_COLOR, linewidth=2.1, label="RT Actual", zorder=4)

    lim_p2 = max(p_b_max, float(np.max(np.abs(p_bat_rt))), float(np.max(np.abs(p_bat_sch))), 0.5)
    ax2.set_ylim(-lim_p2 * 1.16, lim_p2 * 1.16)
    ax2.set_ylabel("Battery Power (kW)", color="#0f172a", fontsize=10.5, fontweight="bold")
    ax2.set_title("[B] Battery Power Dispatch", color="#0f172a", fontsize=11.5, fontweight="bold", pad=24)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=9.5)

    # ---------------- PANEL [C]: BATTERY STATE OF CHARGE (%) ----------------
    soc_sch_pct = rt_df["SoC_sch"].values * 100.0
    soc_rt_pct = rt_df["SoC_rt"].values * 100.0

    ax3.fill_between(hours, 20.0, 90.0, color=RT_COLOR, alpha=0.07, zorder=1)
    ax3.axhline(90.0, color=LIMIT_COLOR, linestyle="--", linewidth=1.15, alpha=0.80, label="SoC Limits (20%, 90%)", zorder=2)
    ax3.axhline(20.0, color=LIMIT_COLOR, linestyle="--", linewidth=1.15, alpha=0.80, zorder=2)
    ax3.plot(hours, soc_sch_pct, color=MPC_COLOR, linestyle="--", linewidth=1.6, label="MPC Planned", zorder=3)
    ax3.plot(hours, soc_rt_pct, color=RT_COLOR, linewidth=2.2, label="RT Actual", zorder=4)

    ax3.set_ylabel("State of Charge (%)", color="#0f172a", fontsize=10.5, fontweight="bold")
    ax3.set_title("[C] Battery State of Charge", color="#0f172a", fontsize=11.5, fontweight="bold", pad=24)
    ax3.set_ylim(10, 100)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=9.5)

    # ---------------- PANEL [D]: GRID IMPORT & PV CURTAILMENT ----------------
    grid_sch = rt_df["P_grid_sch_kW"].values
    grid_rt = rt_df["P_grid_rt_kW"].values
    curt_rt = rt_df["P_curt_rt_kW"].values

    ax4.axhline(0.0, color="#64748b", linewidth=0.9, zorder=1)
    ax4.fill_between(hours, 0, grid_rt, color=RT_COLOR, alpha=0.10, zorder=1)
    ax4.plot(hours, grid_sch, color=MPC_COLOR, linestyle="--", linewidth=1.6, label="MPC Grid Import", zorder=3)
    ax4.plot(hours, grid_rt, color=RT_COLOR, linewidth=2.1, label="RT Grid Import", zorder=4)

    curt_mask = _enclose_mask(curt_rt)
    has_curt = bool(np.any(curt_mask))
    if has_curt:
        ax4.fill_between(hours, 0, -curt_rt, where=curt_mask, color="#e11d48", alpha=0.22, zorder=2)
        ax4.plot(hours, np.where(curt_mask, -curt_rt, np.nan), color="#be123c", linewidth=1.8, label="RT PV Curtailment", zorder=3)
    else:
        ax4.plot([], [], color="#be123c", linewidth=1.8, label="RT PV Curtailment [None]")

    max_grid = max(float(np.max(grid_rt)), float(np.max(grid_sch)), 1.0)
    max_curt = float(np.max(curt_rt))
    y_low_d = -(max_curt * 1.18) if max_curt > 0.5 else -max_grid * 0.05
    ax4.set_ylim(y_low_d, max_grid * 1.14)
    ax4.set_ylabel("Power (kW)", color="#0f172a", fontsize=10.5, fontweight="bold")
    ax4.set_title("[D] Grid Import & Real-Time PV Curtailment", color="#0f172a", fontsize=11.5, fontweight="bold", pad=24)
    ax4.set_xlabel("Hour of the Day", color="#0f172a", fontsize=11, fontweight="bold")
    ax4.set_xlim(0, 24)
    ax4.set_xticks(np.arange(0, 25, 2))
    ax4.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=9.5)

    fig.subplots_adjust(left=0.065, right=0.985, top=0.945, bottom=0.045, hspace=0.38)
    plt.savefig(save_path, dpi=200, facecolor="#ffffff", edgecolor="none")
    plt.close()
    print(f"Saved 4-panel RT schedule visualization to {save_path}")


def run_rt_pipeline(
    mode: str = "supermarket",
    start_date: str = None,
    horizon: int = 96,
    soc_init: float = 0.50,
    epsilon_tol: float = 0.50,
    ramp_limit_fraction: float = 1.00
):
    """
    End-to-end 24-hour (96-step) pipeline:
      1. Solves 24-Hour Day-Ahead MPC (96 steps) to get baseline scheduled setpoints.
      2. Executes RT secondary controller step-by-step with real measurements.
      3. Validates DC bus power balance.
      4. Saves metrics JSON, timeseries CSV, and 5-panel plot in results_rt/.
    """
    print(f"\n========================================================")
    print(f" STARTING 24-HOUR REAL-TIME CONTROLLER: {mode.upper()}")
    print(f"========================================================")

    from mpc_optimizer import (
        load_battery_sizing,
        fetch_or_load_tariffs,
        get_forecast_and_actual_trajectories,
        solve_mpc_optimization,
        resolve_valid_start_date,
    )

    # 1. Battery Sizing
    sizing = load_battery_sizing(mode)

    # 2. Evaluation Date (Default: 2024-10-24 for 2024 assets, 2022-11-01 for Caltech)
    start_date = resolve_valid_start_date(mode, start_date)
    year = pd.to_datetime(start_date).year

    # 3. Forecast and Ground Truth Trajectories (96 steps = 24 hours = 1 day ahead)
    time_index, pv_f, pv_act, load_f, load_act = get_forecast_and_actual_trajectories(mode, start_date, horizon)

    # 4. Electricity Tariffs for 96 steps
    tariffs, _ = fetch_or_load_tariffs(year, start_date, steps=horizon)

    # 5. Solve 24-Hour Day-Ahead Operational MPC Baseline
    print(f"\nSolving 24-Hour Day-Ahead MPC Baseline (N_p = {horizon} steps, Date: {start_date})...")
    dispatch_mpc_df, mpc_summary = solve_mpc_optimization(
        mode=mode,
        pv_forecast=pv_f,
        load_forecast=load_f,
        tariffs=tariffs,
        sizing_params=sizing,
        dt=0.25,
        soc_init=soc_init
    )

    # 6. Execute Real-Time Secondary Control Simulation
    rt_df, rt_summary = run_rt_compensation(
        mode=mode,
        time_index=time_index,
        pv_forecast=pv_f,
        pv_actual=pv_act,
        load_forecast=load_f,
        load_actual=load_act,
        tariffs=tariffs,
        dispatch_mpc_df=dispatch_mpc_df,
        sizing_params=sizing,
        dt=0.25,
        soc_init=soc_init,
        epsilon_tol=epsilon_tol,
        ramp_limit_fraction=ramp_limit_fraction,
        start_date=start_date
    )

    # 7. Persistence & Visualizations
    results_json_path = RESULTS_RT_DIR / f"rt_metrics_{mode}.json"
    results_csv_path = RESULTS_RT_DIR / f"rt_timeseries_{mode}.csv"
    plot_path = RESULTS_RT_DIR / f"rt_schedule_{mode}.png"

    # Export CSV
    rt_df.to_csv(results_csv_path, index=False)
    print(f"Saved RT timeseries data to {results_csv_path}")

    # Export JSON
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(rt_summary, f, indent=2)
    print(f"Saved RT metrics summary to {results_json_path}")

    # Generate 5-Panel Plot
    plot_rt_results(mode, time_index, rt_df, sizing, rt_summary, plot_path)

    print(f"\n--- 24-HOUR RT SIMULATION COMPLETE [{mode.upper()} | {start_date}] ---")
    sch = rt_summary["scheduled_mpc"]
    act = rt_summary["real_time_actual"]
    diff = rt_summary["comparison_delta"]
    print(f"  Grid Cost       : MPC Planned = EUR {sch['grid_cost_eur']:.2f} | RT Actual = EUR {act['grid_cost_eur']:.2f} (Delta: EUR {diff['grid_cost_delta_eur']:+.2f})")
    print(f"  Degradation Cost: MPC Planned = EUR {sch['degradation_cost_eur']:.4f} | RT Actual = EUR {act['degradation_cost_eur']:.4f} (Delta: EUR {diff['degradation_delta_eur']:+.4f})")
    print(f"  PV Curtailment  : {act['curtailed_solar_kwh']:.2f} kWh")
    print(f"  DC Bus Residual : Max Mismatch = {rt_summary['dc_bus_balance']['max_residual_mismatch_kw']:.6f} kW")
    print(f"  Intervals       : {rt_summary['mismatch_categorization']['deficit_intervals']} Deficit / {rt_summary['mismatch_categorization']['surplus_intervals']} Surplus / {rt_summary['mismatch_categorization']['deadband_intervals']} Deadband")
    print(f"========================================================\n")

    return rt_summary


def main():
    parser = argparse.ArgumentParser(description="24-Hour Real-Time Secondary Microgrid Controller")
    parser.add_argument(
        "--mode",
        choices=["supermarket", "ev", "caltech_ev", "all"],
        default="supermarket",
        help="Target asset mode: 'supermarket', 'ev', 'caltech_ev', or 'all'"
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Evaluation start date (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=96,
        help="Prediction horizon in steps (default: 96 = 24h = 1 day ahead)"
    )
    parser.add_argument(
        "--soc-init",
        type=float,
        default=0.50,
        help="Initial battery state of charge (default: 0.50)"
    )
    parser.add_argument(
        "--epsilon-tol",
        type=float,
        default=0.50,
        help="Deadband tolerance in kW (default: 0.50)"
    )
    parser.add_argument(
        "--ramp-limit",
        type=float,
        default=1.00,
        help="Ramp limit fraction of P_B_max per interval (default: 1.00)"
    )
    args = parser.parse_args()

    if args.mode == "all":
        modes = ["supermarket", "ev", "caltech_ev"]
        for m in modes:
            run_rt_pipeline(
                mode=m,
                start_date=args.date,
                horizon=args.horizon,
                soc_init=args.soc_init,
                epsilon_tol=args.epsilon_tol,
                ramp_limit_fraction=args.ramp_limit
            )
    else:
        run_rt_pipeline(
            mode=args.mode,
            start_date=args.date,
            horizon=args.horizon,
            soc_init=args.soc_init,
            epsilon_tol=args.epsilon_tol,
            ramp_limit_fraction=args.ramp_limit
        )


if __name__ == "__main__":
    main()
