"""
Model Predictive Control (MPC) Microgrid Optimizer
===================================================
Solves 24-hour lookahead non-linear operational dispatch for microgrid assets:
  1. Supermarket Facility Load (c_gen) + Solar PV
  2. Lidl Commercial EV Chargers (c_ev) + Solar PV
  3. Caltech Campus EV Fleet (c_ev) + Solar PV

Formulation:
  - Discrete-time NLP over N_p = 96 steps (15-min intervals, 24-hour horizon)
  - Pyomo algebraic modeling with IPOPT interior-point solver
  - Hardware sizing parameters (E_B_max, P_B_max) imported from battery_sizing_results.json
  - Day-ahead forecast inputs (P_PV^f, P_load^f) from trained ML forecaster engine
  - Dynamic calendar aging (C_SoC) & 4th-degree cyclic DoD wear (C_DoD)
  - Piecewise State-of-Charge power derating constraints
  - Real-time forecast mismatch analysis (P_Error) and operational case classification
"""

import os
import sys
import json
import time
import shutil
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Pyomo NLP modeling
import pyomo.environ as pyo

# Project imports
SRC_DIR = Path(__file__).parent.resolve()
ROOT_DIR = SRC_DIR.parent.resolve()
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results_mpc"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from forecaster_engine import load_and_preprocess, get_models, LAGS, STEPS_PER_DAY
try:
    from skforecast.recursive import ForecasterRecursive
except ImportError:
    from skforecast.ForecasterAutoreg import ForecasterAutoreg as _ForecasterAutoreg
    def ForecasterRecursive(estimator, lags, **kwargs):
        return _ForecasterAutoreg(regressor=estimator, lags=lags, **kwargs)
from rte_wholesale_market import RTEWholesaleMarketClient

# Default Hardware Sizing Fallback (overridden by battery_sizing_results.json)
DEFAULT_SIZING = {
    "supermarket": {"E_B_max": 264.46, "P_B_max": 69.31, "name": "Supermarket Facility (c_gen)"},
    "ev": {"E_B_max": 1.29, "P_B_max": 0.65, "name": "Lidl Commercial EV Chargers (c_ev)"},
    "caltech_ev": {"E_B_max": 31.36, "P_B_max": 14.07, "name": "Caltech Campus EV Fleet (c_ev)"}
}

# Recommended 24-hour test dates per asset timeline (Unified on 2024 solar & tariff timeline)
DEFAULT_START_DATES = {
    "supermarket": "2024-10-24",
    "ev": "2024-10-24",
    "caltech_ev": "2024-10-24",
}


def resolve_valid_start_date(mode: str, start_date: str = None) -> str:
    """
    Normalizes start_date across all three microgrid cases onto the unified 2024 solar & tariff timeline:
      - 'supermarket' and 'ev' datasets span 2022-01-01 to 2024-12-31 (valid window with 7d lag: 2022-01-08 .. 2024-12-30).
      - 'caltech_ev' treats its 2022 EV charger demand profile as occurring in 2024 so that all 3 cases
        share the exact same 2024 Solar PV profile (forecast & actual) and 2024 electricity tariffs on any selected date.
        If a 2022/2023 date (YYYY-MM-DD) is passed, it is mapped to 2024-MM-DD for 'caltech_ev'.
    """
    if not start_date:
        return DEFAULT_START_DATES.get(mode, "2024-10-24")
    try:
        ts = pd.to_datetime(start_date)
    except Exception:
        return DEFAULT_START_DATES.get(mode, "2024-10-24")

    if mode == "caltech_ev" and ts.year != 2024:
        try:
            mapped_ts = ts.replace(year=2024)
        except ValueError:
            mapped_ts = pd.Timestamp("2024-02-28")
        mapped_ts = max(pd.Timestamp("2024-01-08"), min(pd.Timestamp("2024-12-30"), mapped_ts))
        mapped_str = mapped_ts.strftime("%Y-%m-%d")
        print(f"  [Date Resolver] Mapped '{start_date}' -> '{mapped_str}' (2024 unified solar & tariff timeline for caltech_ev).")
        return mapped_str

    if ts < pd.Timestamp("2022-01-08") or ts > pd.Timestamp("2024-12-30"):
        fallback = DEFAULT_START_DATES.get(mode, "2024-10-24")
        print(f"  [Date Resolver] Note: '{start_date}' is outside [2022-01-08..2024-12-30]; using '{fallback}' for {mode}.")
        return fallback
    return ts.strftime("%Y-%m-%d")


def load_battery_sizing(mode: str):
    """Loads established hardware sizing parameters from battery_sizing_results.json."""
    json_path = SRC_DIR / "battery_sizing_results.json"
    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if mode in data:
                return data[mode]
        except Exception as e:
            print(f"Warning: Could not read {json_path}: {e}")
    return DEFAULT_SIZING.get(mode, DEFAULT_SIZING["supermarket"])


def fetch_or_load_tariffs(year: int, start_date: str, steps: int = 96):
    """Loads historic electricity wholesale prices + TURPE & taxes, interpolated to 15-min."""
    cache_path = DATA_DIR / f"historic_wholesale_prices_{year}.parquet"
    client = RTEWholesaleMarketClient()
    if not cache_path.exists():
        try:
            client.fetch_historic_prices_for_year(year)
        except Exception as e:
            print(f"Warning: Failed to fetch {year} wholesale prices ({e}). Using synthetic ToU.")

    if cache_path.exists():
        df_p = pd.read_parquet(cache_path)
        df_p["Date"] = pd.to_datetime(df_p["start_time"]).dt.tz_localize(None)
        df_p = df_p.sort_values("Date").drop_duplicates("Date")

        # Build 15-min time index for the requested evaluation window
        start_ts = pd.to_datetime(start_date)
        dt_idx = pd.date_range(start_ts, periods=steps, freq="15min")
        df_eval = pd.DataFrame({"Date": dt_idx})

        df_merged = pd.merge_asof(
            df_eval,
            df_p[["Date", "total_price_eur_kwh"]],
            on="Date",
            direction="nearest"
        )
        tariffs = df_merged["total_price_eur_kwh"].fillna(0.12).values
        return tariffs, dt_idx
    else:
        # Synthetic French Time-of-Use tariff fallback
        start_ts = pd.to_datetime(start_date)
        dt_idx = pd.date_range(start_ts, periods=steps, freq="15min")
        hours = dt_idx.hour
        tariffs = np.where((hours >= 17) & (hours <= 21), 0.22, 0.12)
        return tariffs, dt_idx


def get_forecast_and_actual_trajectories(mode: str, start_date: str, horizon: int = 96):
    """
    Retrieves the 24-hour (96-step) day-ahead forecast and ground truth actuals for both PV and Load
    starting at any selected `start_date`.
    Dynamically extracts the 672-step (7-day) historical lag window immediately preceding `start_date`.
    """
    start_date = resolve_valid_start_date(mode, start_date)
    start_ts = pd.to_datetime(start_date)
    print(f"\n--- Generating Day-Ahead Forecasts for Mode: {mode.upper()} (Date: {start_date}, Horizon: {horizon} steps) ---")

    # Target identifiers
    load_target_key = "con" if mode == "supermarket" else ("ev" if mode == "ev" else "caltech")

    # 1. Load PV Forecast and Actual (Unified 2024 Solar PV profile across all 3 cases)
    df_pv, train_pv_default, _, _, target_col_pv, exog_cols_pv = load_and_preprocess("pv")
    if start_ts.year == 2022:
        train_pv = df_pv[df_pv.index < "2022-09-01"]
    else:
        train_pv = train_pv_default  # < 2024-01-01

    hist_pv = df_pv[df_pv.index < start_ts]
    eval_pv = df_pv[df_pv.index >= start_ts]
    if len(eval_pv) < horizon:
        raise ValueError(f"Insufficient PV data after {start_date}: found {len(eval_pv)} steps, need {horizon}.")

    forecaster_pv = ForecasterRecursive(estimator=get_models("pv")["LGBM"], lags=LAGS)
    forecaster_pv.fit(y=train_pv[target_col_pv], exog=train_pv[exog_cols_pv])
    lw_pv = hist_pv[target_col_pv].iloc[-max(LAGS):]
    pv_forecast = forecaster_pv.predict(
        steps=horizon,
        last_window=lw_pv,
        exog=eval_pv[exog_cols_pv].iloc[:horizon]
    ).values
    pv_forecast = np.clip(pv_forecast, 0.0, None)
    pv_actual = eval_pv[target_col_pv].iloc[:horizon].values
    time_index = eval_pv.index[:horizon]

    # 2. Load Asset Demand Forecast and Actual
    # For Caltech EV ('caltech'), treat its 2022 EV charger demand dataset as occurring in 2024
    # by pulling the corresponding calendar day (MM-DD) from 2022 while keeping 2024 PV & Tariffs.
    df_load, train_load_default, _, _, target_col_load, exog_cols_load = load_and_preprocess(load_target_key)
    if load_target_key == "caltech":
        try:
            load_ts = start_ts.replace(year=2022)
        except ValueError:
            load_ts = pd.Timestamp("2022-02-28")
        load_ts = max(pd.Timestamp("2022-01-08"), min(pd.Timestamp("2022-12-30"), load_ts))
        train_load = train_load_default  # < 2022-09-01
        print(f"  [Caltech 2024 Alignment] Pairing 2024 Solar PV & Tariffs ({start_date}) with Caltech EV profile from {load_ts.strftime('%Y-%m-%d')}.")
    else:
        load_ts = start_ts
        if load_ts.year == 2022:
            train_load = df_load[df_load.index < "2022-09-01"]
        else:
            train_load = train_load_default

    hist_load = df_load[df_load.index < load_ts]
    eval_load = df_load[df_load.index >= load_ts]
    if len(eval_load) < horizon:
        raise ValueError(f"Insufficient Load data after {load_ts}: found {len(eval_load)} steps, need {horizon}.")

    best_regressor = "LGBM" if load_target_key in ["con", "caltech"] else "XGB"
    forecaster_load = ForecasterRecursive(estimator=get_models(load_target_key)[best_regressor], lags=LAGS)
    forecaster_load.fit(y=train_load[target_col_load], exog=train_load[exog_cols_load])
    lw_load = hist_load[target_col_load].iloc[-max(LAGS):]
    load_forecast = forecaster_load.predict(
        steps=horizon,
        last_window=lw_load,
        exog=eval_load[exog_cols_load].iloc[:horizon]
    ).values
    load_forecast = np.clip(load_forecast, 0.0, None)
    if load_target_key == "ev":
        load_forecast = np.where(load_forecast < 0.25, 0.08, load_forecast)
    load_actual = eval_load[target_col_load].iloc[:horizon].values

    print(f"Successfully generated {horizon}-step trajectories for {start_date}:")
    print(f"  PV Generation  : Forecast Peak={pv_forecast.max():.2f} kW (Mean={pv_forecast.mean():.2f} kW) | Actual Peak={pv_actual.max():.2f} kW (Mean={pv_actual.mean():.2f} kW)")
    print(f"  Asset Load     : Forecast Peak={load_forecast.max():.2f} kW (Mean={load_forecast.mean():.2f} kW) | Actual Peak={load_actual.max():.2f} kW (Mean={load_actual.mean():.2f} kW)")

    return time_index, pv_forecast, pv_actual, load_forecast, load_actual


def solve_mpc_optimization(
    mode: str,
    pv_forecast: np.ndarray,
    load_forecast: np.ndarray,
    tariffs: np.ndarray,
    sizing_params: dict,
    dt: float = 0.25,
    soc_init: float = 0.50
):
    """
    Formulates and solves the operational Non-Linear Model Predictive Control (NLP)
    using Pyomo and IPOPT.
    """
    N_p = len(pv_forecast)
    E_B_max = float(sizing_params["E_B_max"])
    P_B_max = float(sizing_params["P_B_max"])

    # System Technical Efficiencies
    eta_pvinverter = 0.99
    eta_mppt = 0.99
    eta_acdc = 0.99
    eta_dcac = 0.99
    eta_c = 0.95
    eta_d = 0.95

    # Operating SoC and Inverter Derating Parameters
    SoC_min = 0.20
    SoC_max = 0.90
    D_ch = 0.90
    D_dis = 0.20

    # Economic & Degradation Parameters
    C_0 = 500.0 * E_B_max + 100.0 * P_B_max  # Battery replacement capital cost [EUR]
    CF_max = 0.20                            # Max allowable capacity fade (20%)
    alpha = 0.05
    beta = 0.01

    # Build Pyomo Non-Linear Model
    model = pyo.ConcreteModel(name=f"MPC_{mode}")
    model.K = pyo.RangeSet(0, N_p - 1)

    # Decision Variables
    model.P_grid = pyo.Var(model.K, domain=pyo.NonNegativeReals, initialize=5.0)
    model.P_ch = pyo.Var(model.K, domain=pyo.NonNegativeReals, bounds=(0, P_B_max), initialize=0.0)
    model.P_dis = pyo.Var(model.K, domain=pyo.NonNegativeReals, bounds=(0, P_B_max), initialize=0.0)
    model.E_B = pyo.Var(model.K, domain=pyo.NonNegativeReals, bounds=(SoC_min * E_B_max, SoC_max * E_B_max), initialize=soc_init * E_B_max)
    model.P_curt = pyo.Var(model.K, domain=pyo.NonNegativeReals, initialize=0.0)

    # Constraints
    # 1. DC Bus Power Balance:
    # (P_PV^f * eta_mppt / eta_pvinverter) + P_grid * eta_acdc + P_dis = (P_load^f / eta_dcac) + P_ch + P_curt
    def power_balance_rule(m, k):
        pv_gen = (pv_forecast[k] / eta_pvinverter) * eta_mppt
        load_dem = load_forecast[k] / eta_dcac
        return pv_gen + m.P_grid[k] * eta_acdc + m.P_dis[k] == load_dem + m.P_ch[k] + m.P_curt[k]
    model.PowerBalance = pyo.Constraint(model.K, rule=power_balance_rule)

    # 2. Battery Energy Dynamics:
    def energy_dynamics_rule(m, k):
        delta_e = (m.P_ch[k] * eta_c - m.P_dis[k] / eta_d) * dt
        if k == 0:
            return m.E_B[k] == soc_init * E_B_max + delta_e
        else:
            return m.E_B[k] == m.E_B[k-1] + delta_e
    model.EnergyDynamics = pyo.Constraint(model.K, rule=energy_dynamics_rule)

    # 3. Dynamic Inverter Power Derating as function of SoC:
    # P_ch <= P_B_max / (1 - D_ch) * (1 - SoC)
    def derating_charge_rule(m, k):
        soc = m.E_B[k] / E_B_max
        return m.P_ch[k] <= (P_B_max / (1.0 - D_ch)) * (1.0 - soc)
    model.DeratingCharge = pyo.Constraint(model.K, rule=derating_charge_rule)

    # P_dis <= P_B_max / D_dis * SoC
    def derating_discharge_rule(m, k):
        soc = m.E_B[k] / E_B_max
        return m.P_dis[k] <= (P_B_max / D_dis) * soc
    model.DeratingDischarge = pyo.Constraint(model.K, rule=derating_discharge_rule)

    # Objective Function: Min Sum [ Grid_Cost + C_SoC + C_DoD + 1e-4 * P_curt ]
    def objective_rule(m):
        cost_terms = []
        for k in m.K:
            # 1. Grid Import Cost
            grid_cost = m.P_grid[k] * dt * tariffs[k]

            # 2. Calendar Aging Cost:
            # C_SoC = C_0 * (alpha * SoC - beta) / (CF_max * 15 * 8760) * dt
            soc = m.E_B[k] / E_B_max
            c_soc = C_0 * (alpha * soc - beta) / (CF_max * 15.0 * 8760.0) * dt

            # 3. Cyclic Depth-of-Discharge Wear Cost:
            # delta_L = P_dis * dt / E_B_max
            # N_tot = (1.06*delta_L^4 - 2.80*delta_L^3 + 2.66*delta_L^2 - 1.07*delta_L + 0.17)*1e5
            # C_DoD = C_0 * delta_L / N_tot
            delta_L = (m.P_dis[k] * dt) / E_B_max
            n_tot = (1.06 * (delta_L**4) - 2.80 * (delta_L**3) + 2.66 * (delta_L**2) - 1.07 * delta_L + 0.17) * 1e5
            c_dod = C_0 * (delta_L / n_tot)

            # PV Curtailment soft penalty
            curt_cost = 1e-4 * m.P_curt[k]

            cost_terms.append(grid_cost + c_soc + c_dod + curt_cost)
        return sum(cost_terms)
    model.Objective = pyo.Objective(rule=objective_rule, sense=pyo.minimize)

    # Solve with IPOPT
    ipopt_exe = shutil.which('ipopt') or r'C:\Users\alesk\miniconda3\Library\bin\ipopt.EXE'
    solver = pyo.SolverFactory('ipopt', executable=ipopt_exe)
    solver.options['max_iter'] = 3000
    solver.options['tol'] = 1e-6
    solver.options['print_level'] = 0  # Clean output

    print(f"\nSolving Pyomo NLP ({N_p} steps) with IPOPT solver...")
    t0 = time.time()
    results = solver.solve(model, tee=False)
    solve_time = time.time() - t0
    print(f"IPOPT Solve completed in {solve_time:.3f} s (Status: {results.solver.status}, Termination: {results.solver.termination_condition})")

    # Extract scheduled trajectory
    p_grid_sch = np.array([pyo.value(model.P_grid[k]) for k in model.K])
    p_ch_sch = np.array([pyo.value(model.P_ch[k]) for k in model.K])
    p_dis_sch = np.array([pyo.value(model.P_dis[k]) for k in model.K])
    e_b_sch = np.array([pyo.value(model.E_B[k]) for k in model.K])
    soc_sch = e_b_sch / E_B_max
    p_curt_sch = np.array([pyo.value(model.P_curt[k]) for k in model.K])

    # Compute interval degradation costs
    c_soc_arr = np.array([C_0 * (alpha * soc_sch[k] - beta) / (CF_max * 15.0 * 8760.0) * dt for k in range(N_p)])
    delta_L_arr = (p_dis_sch * dt) / E_B_max
    n_tot_arr = (1.06 * (delta_L_arr**4) - 2.80 * (delta_L_arr**3) + 2.66 * (delta_L_arr**2) - 1.07 * delta_L_arr + 0.17) * 1e5
    c_dod_arr = np.array([C_0 * (delta_L_arr[k] / n_tot_arr[k]) for k in range(N_p)])

    total_grid_cost = float(np.sum(p_grid_sch * dt * tariffs))
    total_soc_cost = float(np.sum(c_soc_arr))
    total_dod_cost = float(np.sum(c_dod_arr))
    total_deg_cost = total_soc_cost + total_dod_cost
    total_obj = total_grid_cost + total_deg_cost
    grid_energy_imported = float(np.sum(p_grid_sch * dt))

    # Baseline comparison: PV self-consumption only (No Battery / No MPC, zero re-injection)
    pv_dc = (pv_forecast / eta_pvinverter) * eta_mppt
    load_dc = load_forecast / eta_dcac
    p_grid_no_mpc = np.maximum(0.0, load_dc - pv_dc) / eta_acdc
    baseline_grid_energy = float(np.sum(p_grid_no_mpc * dt))
    baseline_grid_cost = float(np.sum(p_grid_no_mpc * dt * tariffs))

    energy_saved_kwh = baseline_grid_energy - grid_energy_imported
    energy_saved_pct = (energy_saved_kwh / baseline_grid_energy * 100.0) if baseline_grid_energy > 1e-6 else 0.0
    grid_cost_saved_eur = baseline_grid_cost - total_grid_cost
    net_cost_saved_eur = baseline_grid_cost - total_obj
    net_cost_saved_pct = (net_cost_saved_eur / baseline_grid_cost * 100.0) if baseline_grid_cost > 1e-6 else 0.0

    dispatch_df = pd.DataFrame({
        "step": range(N_p),
        "P_PV_forecast_kW": pv_forecast,
        "P_load_forecast_kW": load_forecast,
        "tariff_eur_kwh": tariffs,
        "P_grid_sch_kW": p_grid_sch,
        "P_ch_sch_kW": p_ch_sch,
        "P_dis_sch_kW": p_dis_sch,
        "E_B_sch_kWh": e_b_sch,
        "SoC_sch": soc_sch,
        "P_curt_sch_kW": p_curt_sch,
        "C_SoC_eur": c_soc_arr,
        "C_DoD_eur": c_dod_arr,
        "C_deg_total_eur": c_soc_arr + c_dod_arr
    })

    summary = {
        "solve_time_sec": round(solve_time, 3),
        "total_grid_cost_eur": round(total_grid_cost, 2),
        "total_calendar_aging_cost_eur": round(total_soc_cost, 4),
        "total_cyclic_wear_cost_eur": round(total_dod_cost, 4),
        "total_battery_degradation_cost_eur": round(total_deg_cost, 4),
        "total_mpc_operational_cost_eur": round(total_obj, 2),
        "grid_energy_imported_kwh": round(grid_energy_imported, 2),
        "baseline_grid_energy_kwh": round(baseline_grid_energy, 2),
        "baseline_grid_cost_eur": round(baseline_grid_cost, 2),
        "energy_saved_kwh": round(energy_saved_kwh, 2),
        "energy_saved_pct": round(energy_saved_pct, 1),
        "grid_cost_saved_eur": round(grid_cost_saved_eur, 2),
        "net_cost_saved_eur": round(net_cost_saved_eur, 2),
        "net_cost_saved_pct": round(net_cost_saved_pct, 1),
        "battery_discharged_kwh": round(float(np.sum(p_dis_sch * dt)), 2),
        "battery_charged_kwh": round(float(np.sum(p_ch_sch * dt)), 2),
        "curtailed_pv_kwh": round(float(np.sum(p_curt_sch * dt)), 2),
        "final_soc": round(float(soc_sch[-1]), 4)
    }

    return dispatch_df, summary


def analyze_forecast_mismatch(
    dispatch_df: pd.DataFrame,
    pv_actual: np.ndarray,
    load_actual: np.ndarray,
    sizing_params: dict,
    dt: float = 0.25
):
    """
    Evaluates real-time mismatch between forecast schedule and ground-truth measurements.
    Categorizes intervals into Deficit (Cases 1, 2, 3) and Surplus (Cases 1, 2, 3) scenarios.
    """
    eta_mppt = 0.99
    eta_dcac = 0.99

    pv_f = dispatch_df["P_PV_forecast_kW"].values
    load_f = dispatch_df["P_load_forecast_kW"].values

    # Deviations (Actual - Forecast)
    delta_pv = pv_actual - pv_f
    delta_load = load_actual - load_f

    # Net Microgrid Error on DC Bus
    p_error = (delta_pv * eta_mppt) - (delta_load / eta_dcac)

    # Scenario Classification
    scenario_types = []
    case_details = []

    # Real-time Compensated Simulation:
    # Tracks how a real-time secondary controller handles the error mismatch:
    p_ch_rt = []
    p_dis_rt = []
    p_grid_rt = []
    p_curt_rt = []
    soc_rt = []

    E_B_max = sizing_params["E_B_max"]
    P_B_max = sizing_params["P_B_max"]
    SoC_min = 0.20
    SoC_max = 0.90
    eta_c = 0.95
    eta_d = 0.95

    curr_e = 0.50 * E_B_max

    for k in range(len(p_error)):
        dpv = delta_pv[k]
        dld = delta_load[k]
        err = p_error[k]

        # Categorize
        if err < -1e-3:
            s_type = "Deficit"
            if dpv < 0 and dld > 0:
                c_det = "Case 1 (Double Deficit: PV < Fcast & Load > Fcast)"
            elif dpv < 0 and dld <= 0:
                c_det = "Case 2 (PV Deficit Dominates: Both Lower)"
            else:
                c_det = "Case 3 (Load Surge Dominates: Both Higher)"
        elif err > 1e-3:
            s_type = "Surplus"
            if dpv > 0 and dld < 0:
                c_det = "Case 1 (Double Surplus: PV > Fcast & Load < Fcast)"
            elif dpv <= 0 and dld < 0:
                c_det = "Case 2 (Load Drop Dominates: Both Lower)"
            else:
                c_det = "Case 3 (PV Gain Dominates: Both Higher)"
        else:
            s_type = "Balanced"
            c_det = "Exact Forecast Match"

        scenario_types.append(s_type)
        case_details.append(c_det)

        # Real-time power balance compensation logic
        sch_dis = dispatch_df["P_dis_sch_kW"].iloc[k]
        sch_ch = dispatch_df["P_ch_sch_kW"].iloc[k]
        sch_grid = dispatch_df["P_grid_sch_kW"].iloc[k]

        if err < 0:  # Missing power on DC bus
            deficit = abs(err)
            curr_soc = curr_e / E_B_max
            # Can battery discharge more?
            max_avail_dis = min(P_B_max, (P_B_max / 0.20) * curr_soc)
            add_dis = min(deficit, max(0.0, max_avail_dis - sch_dis), (curr_e - SoC_min * E_B_max) * eta_d / dt)
            dis_actual = sch_dis + add_dis
            rem_deficit = deficit - add_dis
            grid_actual = sch_grid + rem_deficit / 0.99
            ch_actual = max(0.0, sch_ch)
            curt_actual = 0.0
        else:  # Surplus power on DC bus
            surplus = err
            curr_soc = curr_e / E_B_max
            # Can battery charge more?
            max_avail_ch = min(P_B_max, (P_B_max / (1.0 - 0.90)) * (1.0 - curr_soc))
            add_ch = min(surplus, max(0.0, max_avail_ch - sch_ch), (SoC_max * E_B_max - curr_e) / (eta_c * dt))
            ch_actual = sch_ch + add_ch
            rem_surplus = surplus - add_ch
            curt_actual = rem_surplus
            dis_actual = max(0.0, sch_dis)
            grid_actual = sch_grid

        # Update RT battery state
        curr_e = curr_e + (ch_actual * eta_c - dis_actual / eta_d) * dt
        curr_e = max(SoC_min * E_B_max, min(SoC_max * E_B_max, curr_e))

        p_ch_rt.append(ch_actual)
        p_dis_rt.append(dis_actual)
        p_grid_rt.append(grid_actual)
        p_curt_rt.append(curt_actual)
        soc_rt.append(curr_e / E_B_max)

    analysis_df = dispatch_df.copy()
    analysis_df["P_PV_actual_kW"] = pv_actual
    analysis_df["P_load_actual_kW"] = load_actual
    analysis_df["Delta_P_PV_kW"] = delta_pv
    analysis_df["Delta_P_load_kW"] = delta_load
    analysis_df["P_Error_kW"] = p_error
    analysis_df["Scenario"] = scenario_types
    analysis_df["Case_Detail"] = case_details
    analysis_df["P_grid_rt_comp_kW"] = p_grid_rt
    analysis_df["P_ch_rt_comp_kW"] = p_ch_rt
    analysis_df["P_dis_rt_comp_kW"] = p_dis_rt
    analysis_df["P_curt_rt_comp_kW"] = p_curt_rt
    analysis_df["SoC_rt_comp"] = soc_rt

    # Error Statistics
    counts = pd.Series(scenario_types).value_counts().to_dict()
    case_counts = pd.Series(case_details).value_counts().to_dict()

    mismatch_stats = {
        "mean_p_error_kw": round(float(np.mean(p_error)), 2),
        "mae_p_error_kw": round(float(np.mean(np.abs(p_error))), 2),
        "max_surplus_kw": round(float(np.max(p_error)), 2),
        "max_deficit_kw": round(float(abs(np.min(p_error))), 2),
        "deficit_intervals": int(counts.get("Deficit", 0)),
        "surplus_intervals": int(counts.get("Surplus", 0)),
        "balanced_intervals": int(counts.get("Balanced", 0)),
        "case_distribution": case_counts
    }

    return analysis_df, mismatch_stats


def plot_mpc_results(
    mode: str,
    time_index: pd.DatetimeIndex,
    analysis_df: pd.DataFrame,
    sizing_params: dict,
    summary: dict,
    mismatch_stats: dict,
    save_path: Path,
    start_date: str = ""
):
    """
    Generates a clean 3-panel purely Day-Ahead MPC visualization:
      [A] Day-Ahead MPC Power Dispatch (Forecast PV, Forecast Load, Scheduled Grid, Signed Battery +Dis/-Chg)
      [B] Scheduled Battery State of Charge (SoC) & Operating Limits
      [C] Day-Ahead Electricity Tariff (EPEX Spot + TURPE + Taxes)
    """
    case_titles = {
        "supermarket": "Supermarket Facility",
        "ev": "Lidl Commercial EV",
        "caltech_ev": "Caltech Campus EV",
    }
    case_label = case_titles.get(mode, sizing_params.get("name", mode))
    date_lbl = f" ({start_date})" if start_date else ""

    hours = np.arange(len(time_index)) / 4.0  # 0 to 23.75 hours
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(15, 11.2), sharex=True,
        gridspec_kw={'height_ratios': [2.4, 1.35, 1.1], 'hspace': 0.32}
    )

    # ---------------- PANEL [A]: DAY-AHEAD POWER DISPATCH (STYLE 1) ----------------
    pv_f = analysis_df["P_PV_forecast_kW"].values
    load_f = analysis_df["P_load_forecast_kW"].values
    grid_sch = analysis_df["P_grid_sch_kW"].values
    p_dis = analysis_df["P_dis_sch_kW"].values
    p_ch = analysis_df["P_ch_sch_kW"].values
    p_curt = analysis_df["P_curt_sch_kW"].values

    # Soft shaded PV generation in background
    ax1.fill_between(hours, 0, pv_f, color="#f59e0b", alpha=0.16, zorder=1)
    ax1.plot(hours, pv_f, label="Forecast PV", color="#d97706", linewidth=1.8, zorder=2)

    # Signed battery power (+Discharge above 0, -Charge below 0) with continuous enclosing outlines
    def _enclose_mask(arr, eps=1e-3):
        active = arr > eps
        padded = np.pad(active, (1, 1), mode="constant", constant_values=False)
        return active | padded[:-2] | padded[2:]

    dis_mask = _enclose_mask(p_dis)
    ax1.fill_between(hours, 0, p_dis, where=dis_mask, color="#7c3aed", alpha=0.22, zorder=2)
    ax1.plot(hours, np.where(dis_mask, p_dis, np.nan), label="Battery Discharge (+)", color="#7c3aed", linewidth=1.8, zorder=3)

    ch_mask = _enclose_mask(p_ch)
    ax1.fill_between(hours, 0, -p_ch, where=ch_mask, color="#10b981", alpha=0.22, zorder=2)
    ax1.plot(hours, np.where(ch_mask, -p_ch, np.nan), label="Battery Charge (−)", color="#059669", linewidth=1.8, zorder=3)

    # Optional scheduled PV curtailment
    has_curt = float(np.max(p_curt)) > 0.01
    if has_curt:
        ax1.plot(hours, p_curt, label="PV Curtailment", color="#64748b", linewidth=1.6, linestyle=":", zorder=3)

    # Crisp foreground lines: Load & Scheduled Grid Import
    ax1.plot(hours, load_f, label="Forecast Load", color="#dc2626", linewidth=2.2, linestyle="-", zorder=4)
    ax1.plot(hours, grid_sch, label="Scheduled Grid Import", color="#2563eb", linewidth=2.1, linestyle="--", zorder=5)

    ax1.axhline(0, color="#64748b", linewidth=0.9, zorder=1)

    max_pos = max(float(np.max(pv_f)), float(np.max(load_f)), float(np.max(grid_sch)), float(np.max(p_dis)), 1.0)
    max_neg = float(np.max(p_ch))
    y_low = -(max_neg * 1.18) if max_neg > 0.5 else -max_pos * 0.04
    ax1.set_ylim(y_low, max_pos * 1.12)

    ax1.set_ylabel("Power (kW)", fontsize=10.5, fontweight="bold")
    ax1.set_title(
        f"[A] Day-Ahead MPC Power Dispatch — {case_label}{date_lbl}",
        fontsize=12.5, fontweight="bold", pad=28
    )
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=6 if has_curt else 5,
        frameon=False,
        fontsize=9.2 if has_curt else 9.5,
        columnspacing=1.2,
    )

    # ---------------- PANEL [B]: SCHEDULED BATTERY SOC ----------------
    ax2.fill_between(hours, 20.0, 90.0, color="#0284c7", alpha=0.08, zorder=1)
    ax2.axhline(90.0, color="#dc2626", linestyle="--", linewidth=1.15, alpha=0.80, label="SoC Limits (20%, 90%)", zorder=2)
    ax2.axhline(20.0, color="#dc2626", linestyle="--", linewidth=1.15, alpha=0.80, zorder=2)
    ax2.plot(hours, analysis_df["SoC_sch"] * 100.0, label="Scheduled SoC (%)", color="#0284c7", linewidth=2.3, zorder=3)

    ax2.set_ylabel("State of Charge (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("[B] Scheduled Battery State of Charge", fontsize=11.5, fontweight="bold", pad=24)
    ax2.set_ylim(10, 100)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )

    # ---------------- PANEL [C]: DAY-AHEAD ELECTRICITY TARIFF ----------------
    tariff = analysis_df["tariff_eur_kwh"].values
    ax3.step(hours, tariff, where="post", color="#0ea5e9", linewidth=2.0, label="Total Tariff (EPEX + TURPE + Taxes)", zorder=3)
    ax3.fill_between(hours, 0, tariff, step="post", color="#0ea5e9", alpha=0.14, zorder=1)
    t_min = float(np.min(tariff))
    t_max = float(np.max(tariff))
    t_pad = max((t_max - t_min) * 0.25, 0.015)
    ax3.set_ylim(max(0.0, t_min - t_pad), t_max + t_pad)
    ax3.set_ylabel("Tariff (EUR/kWh)", fontsize=10.5, fontweight="bold")
    ax3.set_title("[C] Day-Ahead Electricity Tariff (EPEX Spot + TURPE + Taxes)", fontsize=11.5, fontweight="bold", pad=8)
    ax3.set_xlabel("Hour of the Day", fontsize=11, fontweight="bold")
    ax3.set_xlim(0, 24)
    ax3.set_xticks(np.arange(0, 25, 2))
    ax3.grid(True, linestyle=":", alpha=0.55)

    fig.subplots_adjust(left=0.065, right=0.985, top=0.93, bottom=0.06, hspace=0.34)
    fig.savefig(save_path, dpi=220)
    plt.close(fig)
    print(f"Saved publication-quality MPC chart to {save_path}")


def run_mpc_pipeline(mode: str, start_date: str = None, horizon: int = 96, soc_init: float = 0.50):
    """Complete execution pipeline for an individual microgrid MPC asset."""
    print(f"\n=================================================================")
    print(f"  RUNNING MODEL PREDICTIVE CONTROL OPTIMIZER: {mode.upper()}")
    print(f"=================================================================")

    # 1. Hardware Sizing Parameters
    sizing = load_battery_sizing(mode)
    print(f"Loaded Hardware Sizing Configuration:")
    print(f"  Asset Name        : {sizing['name']}")
    print(f"  Battery Capacity  : {sizing['E_B_max']} kWh")
    print(f"  Inverter Power    : {sizing['P_B_max']} kW")
    print(f"  Annual Cost Basis : EUR {sizing.get('annualized_cost_eur', 0):,.2f}")

    # 2. Horizon Date Determination
    start_date = resolve_valid_start_date(mode, start_date)
    year = pd.to_datetime(start_date).year

    # 3. Forecast and Ground Truth Trajectories
    time_index, pv_f, pv_act, load_f, load_act = get_forecast_and_actual_trajectories(mode, start_date, horizon)

    # 4. Electricity Tariffs
    tariffs, dt_idx = fetch_or_load_tariffs(year, start_date, steps=horizon)

    # 5. Non-Linear MPC Optimization
    dispatch_df, summary = solve_mpc_optimization(
        mode=mode,
        pv_forecast=pv_f,
        load_forecast=load_f,
        tariffs=tariffs,
        sizing_params=sizing,
        dt=0.25,
        soc_init=soc_init
    )

    # 6. Real-Time Mismatch and Case Analysis
    analysis_df, mismatch_stats = analyze_forecast_mismatch(
        dispatch_df=dispatch_df,
        pv_actual=pv_act,
        load_actual=load_act,
        sizing_params=sizing,
        dt=0.25
    )

    # 7. Persistence & Visualizations
    results_json_path = RESULTS_DIR / f"mpc_metrics_{mode}.json"
    results_csv_path = RESULTS_DIR / f"mpc_timeseries_{mode}.csv"
    plot_path = RESULTS_DIR / f"mpc_schedule_{mode}.png"

    # Export full timeseries
    analysis_df["timestamp"] = time_index.strftime("%Y-%m-%d %H:%M:%S")
    analysis_df.to_csv(results_csv_path, index=False)

    combined_metrics = {
        "mode": mode,
        "name": sizing["name"],
        "date": start_date,
        "horizon_steps": horizon,
        "horizon_hours": horizon * 0.25,
        "sizing": sizing,
        "summary": summary,
        "mismatch_stats": mismatch_stats,
        "artifacts": {
            "timeseries_csv": str(results_csv_path.name),
            "plot_png": str(plot_path.name)
        }
    }

    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(combined_metrics, f, indent=2)
    print(f"Saved MPC summary metrics to {results_json_path}")

    # Generate 4-panel dashboard plot
    plot_mpc_results(mode, time_index, analysis_df, sizing, summary, mismatch_stats, plot_path, start_date=start_date)

    print(f"\n--- MPC OPTIMIZATION COMPLETE [{mode.upper()} | {start_date}] ---")
    print(f"  Grid Imported Energy : {summary['grid_energy_imported_kwh']:.2f} kWh (Cost: EUR {summary['total_grid_cost_eur']:.2f})")
    print(f"  Battery Discharge    : {summary['battery_discharged_kwh']:.2f} kWh")
    print(f"  Calendar Aging Cost  : EUR {summary['total_calendar_aging_cost_eur']:.4f}")
    print(f"  Cyclic Wear Cost     : EUR {summary['total_cyclic_wear_cost_eur']:.4f}")
    print(f"  Total Degradation    : EUR {summary['total_battery_degradation_cost_eur']:.4f}")
    print(f"  Mean Error Mismatch  : {mismatch_stats['mean_p_error_kw']:+.2f} kW (MAE: {mismatch_stats['mae_p_error_kw']:.2f} kW)")
    print(f"  Operational Cases    : {mismatch_stats['deficit_intervals']} Deficit / {mismatch_stats['surplus_intervals']} Surplus / {mismatch_stats['balanced_intervals']} Balanced")

    return combined_metrics


def main():
    parser = argparse.ArgumentParser(description="Operational Non-Linear MPC Microgrid Optimizer")
    parser.add_argument(
        "--mode",
        choices=["supermarket", "ev", "caltech_ev"],
        default="supermarket",
        help="Target asset mode: 'supermarket', 'ev', or 'caltech_ev'"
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
        help="Prediction horizon in steps (default: 96 = 24h)"
    )
    parser.add_argument(
        "--soc-init",
        type=float,
        default=0.50,
        help="Initial battery state of charge (default: 0.50)"
    )
    args = parser.parse_args()

    run_mpc_pipeline(
        mode=args.mode,
        start_date=args.date,
        horizon=args.horizon,
        soc_init=args.soc_init
    )


if __name__ == "__main__":
    main()
