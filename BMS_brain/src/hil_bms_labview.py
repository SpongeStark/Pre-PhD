# -*- coding: utf-8 -*-
"""
Minimal RT-HIL LabVIEW Interface for BMS (OpenDSS-G DSTCP + 4-Layer RT)
=======================================================================
Exact 3-function LabVIEW workflow (auto-saves CSV every step, <0.5 ms overhead):

  1. initialize(mode)                         -> Load MPC CSV, RT controller, set OpenDSS-G to 15m Daily mode & create HIL CSV
  2. simulation()                             -> stepIn() + wait 900s tick -> read PV & Load -> 4-Layer RT -> [V_A, V_B, V_C, I_A, I_B, I_C] (RMS)
  3. injecter_bms(P_pv, P_load, P_bat)        -> Set actual Battery SoC/state & %Pmpp -> _SolveNoControl -> append CSV row -> [P_pcc, V_com_pu, SoC_pct, pct_pmpp, P_pv_dss]
     (Helper: vi_to_powers(V_A..I_C) -> [P_pv, P_load, P_bat], or one-shot injecter_vi(V_A..I_C))
"""

import csv
import json
import math
import sys
import time
from pathlib import Path
import pandas as pd

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from openDSSGTCP import OpenDSSGTCP, parse_float_token
from rt_controller import RealTimeStepCompensator

V_NOM_LN = 400.0 / math.sqrt(3.0)  # 230.94 V_rms (0.40 kV LL base)
PV_PMPP = 210.0
CASE_PF = {"supermarket": 0.95, "ev": 0.95, "caltech_ev": 1.00}
DEFAULT_SIZING = {
    "supermarket": {"E_B_max": 264.46, "P_B_max": 69.31},
    "ev": {"E_B_max": 1.29, "P_B_max": 0.65},
    "caltech_ev": {"E_B_max": 31.36, "P_B_max": 14.07},
}


def _load_sizing(mode):
    p = _SRC_DIR / "battery_sizing_results.json"
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if mode in data:
                return data[mode]
        except Exception:
            pass
    return DEFAULT_SIZING.get(mode, DEFAULT_SIZING["supermarket"])

CSV_HEADER = [
    "step", "hour", "date",
    "P_load_kW", "P_PV_avail_clipped_kW", "P_PV_dispatched_kW", "P_curt_kW",
    "PV_pct_Pmpp", "P_bat_net_kW", "SoC_pct", "P_grid_pcc_kW", "P_balance_prod_cons_kW",
    "V_pv_pu", "V_load_pu", "V_bat_pu", "V_pcc_pu", "V_common_pu",
    "P_pv_hil_kW", "P_load_hil_kW", "P_bat_hil_kW",
]


def _sum_3ph(tokens, line_idx, term=2):
    base = line_idx * 12 + (0 if term == 1 else 6)
    return sum(parse_float_token(tokens[base + o]) for o in (0, 2, 4))


def _step_and_wait(c, timeout=3.0):
    """Calls stepIn() ONCE and waits for OpenDSS-G's GUI clock to advance by 15 min (900 s)."""
    t0 = parse_float_token(c.getTimeSeconds()[0])
    c.stepIn()
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(0.05)
        t1 = parse_float_token(c.getTimeSeconds()[0])
        if abs(t1 - t0) > 1.0:
            return t1
    return t0


def initialize(mode="supermarket", host="127.0.0.1", port=6345):
    """Loads Day-Ahead MPC CSV, creates 4-Layer RT controller, resets OpenDSS-G, and initializes HIL CSV."""
    root = _SRC_DIR.parent
    sizing = _load_sizing(mode)
    mpc_df = pd.read_csv(root / "results_mpc" / f"mpc_timeseries_{mode}.csv").iloc[:96].reset_index(drop=True)

    date_str = ""
    meta_path = root / "results_mpc" / f"mpc_metrics_{mode}.json"
    if meta_path.exists():
        try:
            date_str = str(json.loads(meta_path.read_text(encoding="utf-8")).get("date", ""))
        except Exception:
            pass

    csv_path = root / "results_opendss" / f"hil_labview_96step_{mode}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(CSV_HEADER)

    simulation.host, simulation.port = host, port
    simulation.k = 0
    simulation.last_k = 0
    simulation.date = date_str
    simulation.csv_path = csv_path
    simulation.mpc = mpc_df
    simulation.pf_load = CASE_PF.get(mode, 0.95)
    simulation.e_max = float(sizing["E_B_max"])
    simulation.p_max = float(sizing["P_B_max"])
    simulation.eb = 0.50 * simulation.e_max
    simulation.rt = RealTimeStepCompensator(
        sizing_params=sizing, dt=0.25, soc_init=0.50,
        initial_p_bat=float(mpc_df["P_dis_sch_kW"].iloc[0] - mpc_df["P_ch_sch_kW"].iloc[0]),
    )

    c = OpenDSSGTCP(host, port, 80000)
    c.startTCPConnection()
    try:
        c.sendCommand("SwtControl.sw_inv.Action=Close")
        c.sendCommand("Edit PVSystem.pv_1 %Pmpp=100.0")
        c.sendCommand(f"Edit Storage.sto_0 kWrated={simulation.p_max} kWhrated={simulation.e_max} %stored=50 %reserve=0 dispMode=DEFAULT state=IDLING")
        msg = c.sendCommand("Set Mode=Daily ControlMode=Time StepSize=15m Number=1 Time=(0,0)")
        time.sleep(0.3)
        return msg
    finally:
        c.closeTCPConnection()


def simulation():
    """
    Step 1 (Python Node 1):
      - Advances OpenDSS-G by 15 min (uncurtailed) & waits for exact clock tick.
      - Reads true PV production, Load consumption, and phase RMS voltages.
      - Computes 4-Layer RT compensation against Day-Ahead MPC row k.
      - Returns RMS [V_A, V_B, V_C, I_A, I_B, I_C] to send to Cinergia emulators.
    """
    k = simulation.k
    row = simulation.mpc.iloc[k]

    c = OpenDSSGTCP(simulation.host, simulation.port, 80000)
    c.startTCPConnection()
    try:
        c.sendCommand("PVSystem.pv_1.%Pmpp=100.0")
        c.sendCommand("Storage.sto_0.state=IDLING")
        _step_and_wait(c)

        ln = [x.lower() for x in c.getLineNames()]
        nd = [x.lower() for x in c.getNodeNames()]
        lp = c.getLinesPowers()
        pu = [parse_float_token(x) for x in c.getVoltsPU()]

        p_pv_avail = max(0.0, _sum_3ph(lp, ln.index("line_pv"), term=2))
        p_load = abs(_sum_3ph(lp, ln.index("line_load"), term=2))
        V_A = pu[nd.index("n_pv.1")] * V_NOM_LN
        V_B = pu[nd.index("n_load.1")] * V_NOM_LN
        V_C = pu[nd.index("n_bat.1")] * V_NOM_LN
    finally:
        c.closeTCPConnection()

    # Live 4-Layer RT compensation vs Day-Ahead MPC trajectory (row k)
    rt_out = simulation.rt.compute_step(
        k=k, pv_meas_kw=p_pv_avail, load_meas_kw=p_load,
        pv_fcast_kw=float(row["P_PV_forecast_kW"]), load_fcast_kw=float(row["P_load_forecast_kW"]),
        sch_ch_kw=float(row["P_ch_sch_kW"]), sch_dis_kw=float(row["P_dis_sch_kW"]),
        sch_grid_kw=float(row["P_grid_sch_kW"]), current_eb_kwh=simulation.eb,
    )
    p_bat_cmd = rt_out["act_dis_kw"] - rt_out["act_ch_kw"]
    p_sink = max(0.0, p_load + rt_out["act_ch_kw"] - rt_out["act_dis_kw"])
    p_pv_cmd = p_sink if (rt_out["act_curt_kw"] > 0.10 and p_pv_avail > p_sink) else p_pv_avail

    # Per-phase RMS currents (Phase A = PV, Phase B = Load, Phase C = Battery +Dis / -Chg)
    I_A = 1000.0 * p_pv_cmd / (3.0 * V_A)
    I_B = 1000.0 * p_load / (3.0 * V_B * simulation.pf_load)
    I_C = 1000.0 * p_bat_cmd / (3.0 * V_C)

    simulation.p_pv_avail = p_pv_avail
    simulation.last_k = k
    simulation.k = (k + 1) % 96
    return [float(V_A), float(V_B), float(V_C), float(I_A), float(I_B), float(I_C)]


def vi_to_powers(V_A, V_B, V_C, I_A, I_B, I_C):
    """Converts measured RMS [V_A, V_B, V_C, I_A, I_B, I_C] from Cinergia/FPGA into 3-phase [P_pv, P_load, P_bat] (kW)."""
    P_pv = max(0.0, 3.0 * float(V_A) * float(I_A) / 1000.0)
    P_load = max(0.0, 3.0 * float(V_B) * abs(float(I_B)) * simulation.pf_load / 1000.0)
    P_bat = 3.0 * float(V_C) * float(I_C) / 1000.0
    return [float(P_pv), float(P_load), float(P_bat)]


def injecter_bms(P_pv, P_load, P_bat):
    """
    Step 2 (Python Node 2):
      - Programs actual Battery state/SoC and %Pmpp curtailment correction in OpenDSS-G.
      - Calls `_SolveNoControl` (re-solves at the SAME step k without advancing time).
      - Auto-appends 1 row to `hil_labview_96step_{mode}.csv` (matching dstcp_96step columns).
      - Returns [P_pcc_kW, V_common_pu, SoC_pct, pct_pmpp, P_pv_dss_kW].
    """
    P_pv, P_load, P_bat = max(0.0, float(P_pv)), max(0.0, float(P_load)), float(P_bat)

    # Update actual Battery SoC & RT ramp memory from hardware feedback
    p_dis = min(max(0.0, P_bat), simulation.p_max)
    p_ch = min(max(0.0, -P_bat), simulation.p_max)
    simulation.eb = max(0.20 * simulation.e_max, min(0.90 * simulation.e_max, simulation.eb + (p_ch * 0.95 - p_dis / 0.95) * 0.25))
    soc_end = 100.0 * simulation.eb / simulation.e_max
    simulation.rt.current_e_b = simulation.eb
    simulation.rt.p_bat_prev = p_dis - p_ch

    # Zero-reinjection %Pmpp ceiling
    p_target_pv = min(P_pv, max(0.0, P_load + p_ch - p_dis))
    pct_pmpp = max(0.01, min(100.0, 100.0 * p_target_pv / PV_PMPP)) if p_target_pv < simulation.p_pv_avail - 0.10 else 100.0

    c = OpenDSSGTCP(simulation.host, simulation.port, 80000)
    c.startTCPConnection()
    try:
        c.sendCommand(f"Storage.sto_0.%stored={soc_end:.4f}")
        if p_dis > 1e-3:
            c.sendCommand(f"Edit Storage.sto_0 state=DISCHARGING %discharge={min(100.0, 100.0*p_dis/simulation.p_max):.4f}")
        elif p_ch > 1e-3:
            c.sendCommand(f"Edit Storage.sto_0 state=CHARGING %charge={min(100.0, 100.0*p_ch/simulation.p_max):.4f}")
        else:
            c.sendCommand("Storage.sto_0.state=IDLING")

        c.sendCommand(f"PVSystem.pv_1.%Pmpp={pct_pmpp:.4f}")
        c.sendCommand("_SolveNoControl")

        ln = [x.lower() for x in c.getLineNames()]
        nd = [x.lower() for x in c.getNodeNames()]
        lp = c.getLinesPowers()
        pu = [parse_float_token(x) for x in c.getVoltsPU()]

        p_pcc = _sum_3ph(lp, ln.index("line_reactor"), term=1)
        p_pv_dss = max(0.0, _sum_3ph(lp, ln.index("line_pv"), term=2))
        p_bat_dss = _sum_3ph(lp, ln.index("line_bat"), term=2)
        p_load_dss = abs(_sum_3ph(lp, ln.index("line_load"), term=2))

        v_pv = pu[nd.index("n_pv.1")]
        v_load = pu[nd.index("n_load.1")]
        v_bat = pu[nd.index("n_bat.1")]
        v_pcc = pu[nd.index("pcc.1")]
        v_com = pu[nd.index("n_common.1")]
    finally:
        c.closeTCPConnection()

    # Auto-append 1 row to CSV (<0.5 ms, E-stop safe)
    k_log = simulation.last_k
    p_curt = max(0.0, simulation.p_pv_avail - p_pv_dss)
    with open(simulation.csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            k_log, round(k_log * 0.25, 2), simulation.date,
            round(p_load_dss, 5), round(simulation.p_pv_avail, 5), round(p_pv_dss, 5), round(p_curt, 5),
            round(pct_pmpp, 4), round(p_bat_dss, 5), round(soc_end, 4), round(p_pcc, 5),
            round(simulation.p_pv_avail - p_load_dss, 5),
            round(v_pv, 6), round(v_load, 6), round(v_bat, 6), round(v_pcc, 6), round(v_com, 6),
            round(P_pv, 5), round(P_load, 5), round(P_bat, 5),
        ])

    return [float(p_pcc), float(v_com), float(soc_end), float(pct_pmpp), float(p_pv_dss)]


def injecter_vi(V_A, V_B, V_C, I_A, I_B, I_C):
    """One-shot alternative to vi_to_powers() + injecter_bms() directly from measured RMS V & I."""
    p_pv, p_load, p_bat = vi_to_powers(V_A, V_B, V_C, I_A, I_B, I_C)
    return injecter_bms(p_pv, p_load, p_bat)


def injecter_fft(V_A, V_B, V_C, I_A, I_B, I_C, ang_VA, ang_VB, ang_VC, ang_IA, ang_IB, ang_IC, in_degrees=True):
    """
    LabVIEW FFT Acquisition Node (50 Hz fundamental RMS magnitudes + phase angles):
      - Automatically recovers active powers P = 3 * V * I * cos(ang_V - ang_I) / 1000.
      - Phase C sign (+Discharging at ~0 deg / -Charging at ~180 deg) is recovered automatically.
      - Set `in_degrees=True` for LabVIEW FFT phase in degrees (default), or `False` for radians.
    """
    k_rad = math.pi / 180.0 if in_degrees else 1.0
    P_pv = abs(3.0 * float(V_A) * float(I_A) * math.cos((float(ang_VA) - float(ang_IA)) * k_rad) / 1000.0)
    P_load = abs(3.0 * float(V_B) * float(I_B) * math.cos((float(ang_VB) - float(ang_IB)) * k_rad) / 1000.0)
    P_bat = 3.0 * float(V_C) * float(I_C) * math.cos((float(ang_VC) - float(ang_IC)) * k_rad) / 1000.0
    return injecter_bms(P_pv, P_load, P_bat)
initialize("supermarket")
for i in range(96):                             # 96 steps x 15 min = 24h
    s = simulation()                            # 1. stepIn() + read PV/Load + 4-Layer RT -> [V_A, V_B, V_C, I_A, I_B, I_C] (RMS)
    a = vi_to_powers(s[0],s[1],s[2],s[3],s[4],s[5])  # (In LabVIEW: Cinergia amplifies s -> FPGA recovers V,I -> powers)
    out = injecter_bms(a[0], a[1], a[2])        # 2. Program Battery SoC/state & %Pmpp + _SolveNoControl