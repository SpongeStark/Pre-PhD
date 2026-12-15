# -*- coding: utf-8 -*-
"""
Simple Cinergia RT-HIL Interface for LabVIEW (Option A)
=======================================================
Clean 4-function LabVIEW Python Session interface + standalone V/I helper:

  Before Loop : `init_hil(mode, source, start_date, use_opendss)`
  Loop Step 1 : `step_rt_get_vi(k)`                         -> [V_A, V_B, V_C, I_A, I_B, I_C]   (Steps 2A + 2B + 2C)
  Loop Step 2 : `step_opendss_feedback(v_a..i_c)`           -> [P_pcc_kW, V_common_pu, SoC_pct]  (Step 2E)
  After Loop  : `close_hil()`                               -> saves CSV & closes DSTCP socket

Phase mapping (AC mode, 3-phase 400 V_LL / 230.94 V_LN base):
  - Phase A: PV Production      (I_A >= 0, PF = 1.0)
  - Phase B: Consumption / Load (I_B >= 0, fixed PF per case: 0.95 or 1.0)
  - Phase C: Battery Operation  (I_C signed: +Discharge / -Charge, PF = 1.0)
"""

import math
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

# Ensure BMS_brain/src is always on sys.path when invoked from LabVIEW Python Node
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from openDSSGTCP import parse_float_token
from mpc_optimizer import load_battery_sizing
from rt_controller import RealTimeStepCompensator
from opendss_dstcp_controller import (
    CASE_CONFIGS,
    OpenDSSGDSTCPController,
    RESULTS_DSS_DIR,
    ROOT_DIR,
)

V_NOM_LN = 400.0 / math.sqrt(3.0)  # 230.9401 V_rms (0.40 kV LL base in OpenDSS)

# Persistent in-memory session (stays alive while LabVIEW keeps Python Session open)
_SESSION = {}


def get_vi_setpoints(
    p_pv_kw: float,
    p_load_kw: float,
    p_bat_kw: float,
    v_a_pu: float = 1.0,
    v_b_pu: float = 1.0,
    v_c_pu: float = 1.0,
    pf_load: float = 0.95,
) -> list:
    """
    Step 2C: Converts 3-phase active powers (kW) into per-phase AC RMS Voltage (V)
    and Current (A) setpoints for LabVIEW.

    Returns: [V_A, V_B, V_C, I_A, I_B, I_C]
      - I_C > 0 : Discharging (in-phase)
      - I_C < 0 : Charging    (180 deg inverted waveform)
    """
    v_a = max(50.0, float(v_a_pu) * V_NOM_LN)
    v_b = max(50.0, float(v_b_pu) * V_NOM_LN)
    v_c = max(50.0, float(v_c_pu) * V_NOM_LN)

    i_a = (max(0.0, float(p_pv_kw)) * 1000.0) / (3.0 * v_a)
    i_b = (max(0.0, float(p_load_kw)) * 1000.0) / (3.0 * v_b * float(pf_load))
    i_c = (float(p_bat_kw) * 1000.0) / (3.0 * v_c)

    return [round(v_a, 4), round(v_b, 4), round(v_c, 4), round(i_a, 4), round(i_b, 4), round(i_c, 4)]


def _sum_3ph_term(tokens, line_idx: int, term: int = 1) -> float:
    base = line_idx * 12 + (0 if term == 1 else 6)
    return sum(parse_float_token(tokens[base + offset]) for offset in (0, 2, 4))


def init_hil(
    mode: str = "supermarket",
    source: str = "rt",
    start_date: str = "",
    use_opendss: bool = True,
    tcp_ip: str = "127.0.0.1",
    tcp_port: int = 6345,
) -> list:
    """
    PHASE 1 (Before LabVIEW For-Loop):
      - Loads the 96-step Day-Ahead MPC schedule & syncs LoadShape.dss (192x7.5m sub-steps).
      - Initializes the 4-Layer `RealTimeStepCompensator` (SoC = 50%).
      - Connects to OpenDSS-G DSTCP once and compiles `Master.dss` (if `use_opendss=True`).

    Returns: [dss_online (1/0), nom_kw, bat_kw_rated, bat_kwh_rated]
    """
    if _SESSION.get("dss_online") and _SESSION.get("ctrl") is not None:
        try:
            _SESSION["ctrl"].close()
        except Exception:
            pass
    _SESSION.clear()

    cfg = CASE_CONFIGS[mode]
    sizing = load_battery_sizing(mode)
    ctrl = OpenDSSGDSTCPController(tcp_ip=tcp_ip, tcp_port=tcp_port, step_delay=0.35)
    s_date = start_date.strip() if start_date and start_date.strip() else None
    mpc_df, m_load_arr, m_solar_arr, m_bess_arr, resolved_date = (
        ctrl.sync_case_loadshapes_for_date(mode, s_date)
    )

    rt_comp = RealTimeStepCompensator(
        sizing_params=sizing,
        dt=0.25,
        soc_init=0.50,
        epsilon_tol=0.50,
        ramp_limit_fraction=1.00,
        initial_p_bat=float(mpc_df["P_dis_sch_kW"].iloc[0] - mpc_df["P_ch_sch_kW"].iloc[0]),
    )

    dss_online = False
    prev_sim_sec = 0.0
    idx = {
        "line_pcc": 0, "line_pv": 2, "line_bat": 3, "line_load": 4,
        "node_pcc": 6, "node_common": 9, "node_pv": 12, "node_bat": 15, "node_load": 18,
    }

    if use_opendss:
        master_path = ROOT_DIR / cfg["folder"] / "Master.dss"
        try:
            ctrl.connect()
            if master_path.exists():
                ctrl.odg.sendCommand(f'compile "{master_path}"')
                time.sleep(ctrl.step_delay)

            str_load = " ".join(f"{v:.6f}" for v in np.repeat(m_load_arr, 2))
            str_solar = " ".join(f"{v:.6f}" for v in np.repeat(m_solar_arr, 2))
            str_bess = " ".join(f"{v:.4f}" for v in np.repeat(m_bess_arr, 2))
            ctrl.odg.sendCommand(f"Edit LoadShape.target_load_shape npts=192 sinterval=450 mult=[{str_load}]")
            ctrl.odg.sendCommand(f"Edit LoadShape.solar_shape npts=192 sinterval=450 mult=[{str_solar}]")
            ctrl.odg.sendCommand(f"Edit LoadShape.bess_dispatch npts=192 sinterval=450 mult=[{str_bess}]")
            ctrl.odg.sendCommand(
                "set time=(0,0) mode=Daily controlmode=time stepsize=450s number=1 maxiterations=50 maxcontroliter=100"
            )
            ctrl.odg.sendCommand("SwtControl.sw_inv.Action=Close")
            ctrl.odg.sendCommand(f"Edit Load.load_1 kW={cfg['nom_kw']} pf={cfg['pf']} daily=target_load_shape")
            ctrl.odg.sendCommand(
                "Edit PVSystem.pv_1 kVA=210.0 Pmpp=210.0 %Pmpp=100.0 %Cutin=0 %Cutout=0 irradiance=1 daily=solar_shape"
            )
            ctrl.odg.sendCommand(
                f"Edit Storage.sto_0 kWrated={cfg['bat_kw']} kWhrated={cfg['bat_kwh']} %stored=50 %reserve=0 dispMode=DEFAULT state=IDLING"
            )
            time.sleep(0.1)

            line_names = [ln.lower() for ln in ctrl.odg.getLineNames()]
            node_names = [nd.lower() for nd in ctrl.odg.getNodeNames()]
            idx["line_pcc"] = line_names.index("line_reactor") if "line_reactor" in line_names else 0
            idx["line_pv"] = line_names.index("line_pv") if "line_pv" in line_names else 2
            idx["line_bat"] = line_names.index("line_bat") if "line_bat" in line_names else 3
            idx["line_load"] = line_names.index("line_load") if "line_load" in line_names else 4
            idx["node_pcc"] = node_names.index("pcc.1") if "pcc.1" in node_names else 6
            idx["node_common"] = node_names.index("n_common.1") if "n_common.1" in node_names else 9
            idx["node_pv"] = node_names.index("n_pv.1") if "n_pv.1" in node_names else 12
            idx["node_bat"] = node_names.index("n_bat.1") if "n_bat.1" in node_names else 15
            idx["node_load"] = node_names.index("n_load.1") if "n_load.1" in node_names else 18

            prev_sim_sec = ctrl._get_sim_time_sec()
            dss_online = True
        except Exception as exc:
            print(f"  [HIL Init] OpenDSS-G TCP not connected ({exc}); running offline profile mode.")
            dss_online = False

    _SESSION.update({
        "mode": mode,
        "source": source.lower(),
        "date": resolved_date,
        "cfg": cfg,
        "ctrl": ctrl,
        "mpc_df": mpc_df,
        "m_load": m_load_arr,
        "m_solar": m_solar_arr,
        "rt_comp": rt_comp,
        "dss_online": dss_online,
        "prev_sim_sec": prev_sim_sec,
        "idx": idx,
        "sim_eb_kwh": 0.50 * float(cfg["bat_kwh"]),
        "v_pu": {"pcc": 1.0, "common": 1.0, "pv": 1.0, "load": 1.0, "bat": 1.0},
        "pending": {},
        "records": [],
    })
    return [1.0 if dss_online else 0.0, float(cfg["nom_kw"]), float(cfg["bat_kw"]), float(cfg["bat_kwh"])]


def step_rt_get_vi(k: int) -> list:
    """
    PHASE 2 — Steps 2A + 2B + 2C (LabVIEW Python Node 1, Start of step k):
      - 2A: Advances OpenDSS-G Stage 1 (+7.5m sense) with uncurtailed PV & idle BESS.
      - 2B: Runs 4-Layer `RealTimeStepCompensator.compute_step()` against MPC row `k`.
      - 2C: Converts commanded powers (kW) & bus voltages (pu) to RMS [V_A, V_B, V_C, I_A, I_B, I_C].
    """
    if not _SESSION:
        init_hil()
    k = int(k)
    s = _SESSION
    cfg = s["cfg"]
    ctrl = s["ctrl"]
    row_mpc = s["mpc_df"].iloc[k]

    # Expected uncurtailed PV from solar shape
    s_mult = float(s["m_solar"][k])
    p_dc_uncurt = ctrl.pv_pmpp * s_mult
    if p_dc_uncurt < 0.05:
        p_pv_shape_k = 0.0
    else:
        eta = float(np.interp(min(1.0, p_dc_uncurt / ctrl.pv_kva), ctrl.eff_x, ctrl.eff_y))
        p_pv_shape_k = min(ctrl.pv_kva, p_dc_uncurt * eta)

    p_pv_avail = p_pv_shape_k
    p_load_meas = float(row_mpc["P_load_actual_kW"])

    # --- Step 2A: OpenDSS-G Stage 1 (+7.5m Sense) ---
    if s["dss_online"]:
        idx = s["idx"]
        ctrl.odg.sendCommand(f"Edit Load.load_1 kW={cfg['nom_kw']} pf={cfg['pf']}")
        ctrl.odg.sendCommand("PVSystem.pv_1.%Pmpp=100.0")
        ctrl.odg.sendCommand("Storage.sto_0.state=IDLING")
        s["prev_sim_sec"] = ctrl._advance_substep(s["prev_sim_sec"])

        lp = ctrl.odg.getLinesPowers()
        p_pv_probe = max(0.0, _sum_3ph_term(lp, idx["line_pv"], term=2))
        p_load_probe = abs(_sum_3ph_term(lp, idx["line_load"], term=2))
        p_pv_avail = max(p_pv_probe, p_pv_shape_k)
        if p_load_probe > 0.01:
            p_load_meas = p_load_probe

        vpu = ctrl.odg.getVoltsPU()
        s["v_pu"] = {
            "pcc": parse_float_token(vpu[idx["node_pcc"]]),
            "common": parse_float_token(vpu[idx["node_common"]]),
            "pv": parse_float_token(vpu[idx["node_pv"]]),
            "load": parse_float_token(vpu[idx["node_load"]]),
            "bat": parse_float_token(vpu[idx["node_bat"]]),
        }

    # --- Step 2B: 4-Layer RT Secondary Controller (or MPC Direct) ---
    bat_kw_rated = float(cfg["bat_kw"])
    bat_kwh_rated = float(cfg["bat_kwh"])
    sim_eb_kwh = float(s["sim_eb_kwh"])
    soc_start_pct = (sim_eb_kwh / bat_kwh_rated) * 100.0 if bat_kwh_rated > 0 else 50.0

    if s["source"] == "rt":
        rt_out = s["rt_comp"].compute_step(
            k=k,
            pv_meas_kw=p_pv_avail,
            load_meas_kw=p_load_meas,
            pv_fcast_kw=float(row_mpc["P_PV_forecast_kW"]),
            load_fcast_kw=float(row_mpc["P_load_forecast_kW"]),
            sch_ch_kw=float(row_mpc["P_ch_sch_kW"]),
            sch_dis_kw=float(row_mpc["P_dis_sch_kW"]),
            sch_grid_kw=float(row_mpc["P_grid_sch_kW"]),
            current_eb_kwh=sim_eb_kwh,
        )
        p_ch_cmd = float(rt_out["act_ch_kw"])
        p_dis_cmd = float(rt_out["act_dis_kw"])
        rt_curt_cmd = float(rt_out["act_curt_kw"])
    else:
        max_ch = max(0.0, ((90.0 - soc_start_pct) / 100.0) * bat_kwh_rated / (0.95 * 0.25))
        max_dis = max(0.0, ((soc_start_pct - 20.0) / 100.0) * bat_kwh_rated * 0.95 / 0.25)
        p_ch_cmd = min(float(row_mpc["P_ch_sch_kW"]), bat_kw_rated, max_ch)
        p_dis_cmd = min(float(row_mpc["P_dis_sch_kW"]), bat_kw_rated, max_dis, p_load_meas)
        rt_curt_cmd = max(0.0, p_pv_avail - max(0.0, p_load_meas + p_ch_cmd - p_dis_cmd))

    p_local_sink = max(0.0, p_load_meas + p_ch_cmd - p_dis_cmd)
    p_pv_cmd = p_local_sink if (rt_curt_cmd > 0.10 and p_pv_avail > p_local_sink) else p_pv_avail
    p_bat_net_cmd = p_dis_cmd - p_ch_cmd

    # --- Step 2C: Power -> Per-Phase AC V_rms, I_rms ---
    vi = get_vi_setpoints(
        p_pv_kw=p_pv_cmd,
        p_load_kw=p_load_meas,
        p_bat_kw=p_bat_net_cmd,
        v_a_pu=s["v_pu"]["pv"],
        v_b_pu=s["v_pu"]["load"],
        v_c_pu=s["v_pu"]["bat"],
        pf_load=float(cfg["pf"]),
    )

    s["pending"] = {
        "k": k,
        "p_pv_avail": p_pv_avail,
        "p_pv_cmd": p_pv_cmd,
        "p_load_cmd": p_load_meas,
        "p_bat_cmd": p_bat_net_cmd,
        "soc_start_pct": soc_start_pct,
        "vi_set": vi,
    }
    return vi


def step_opendss_feedback(
    v_a: float,
    v_b: float,
    v_c: float,
    i_a: float,
    i_b: float,
    i_c: float,
) -> list:
    """
    PHASE 2 — Step 2E (End of step k in LabVIEW For-Loop):
      - Converts measured [V_A, V_B, V_C, I_A, I_B, I_C] back to 3-phase kW.
      - Updates true Battery SoC and `rt_comp.p_bat_prev` from physical feedback.
      - Sends updated Load, Storage, and PV %Pmpp to OpenDSS-G and calls `stepIn()`.

    Returns: [P_grid_pcc_kW, V_common_pu, SoC_end_pct]
    """
    s = _SESSION
    cfg = s["cfg"]
    ctrl = s["ctrl"]
    pend = s["pending"]
    k = int(pend["k"])
    pf_load = float(cfg["pf"])
    bat_kw_rated = float(cfg["bat_kw"])
    bat_kwh_rated = float(cfg["bat_kwh"])

    # Reconstruct 3-phase powers (kW) from measured V_rms, I_rms
    p_pv_hil = max(0.0, (3.0 * float(v_a) * float(i_a)) / 1000.0)
    p_load_hil = max(0.0, (3.0 * float(v_b) * abs(float(i_b)) * pf_load) / 1000.0)
    p_bat_hil = (3.0 * float(v_c) * float(i_c)) / 1000.0  # +Discharge / -Charge

    # Update Battery energy state from hardware-measured battery power
    sim_eb_start = float(s["sim_eb_kwh"])
    soc_start_pct = (sim_eb_start / bat_kwh_rated) * 100.0 if bat_kwh_rated > 0 else 50.0
    if p_bat_hil >= 0.0:
        max_dis = max(0.0, ((soc_start_pct - 20.0) / 100.0) * bat_kwh_rated * 0.95 / 0.25)
        p_dis_act = min(p_bat_hil, bat_kw_rated, max_dis)
        p_ch_act = 0.0
    else:
        max_ch = max(0.0, ((90.0 - soc_start_pct) / 100.0) * bat_kwh_rated / (0.95 * 0.25))
        p_ch_act = min(abs(p_bat_hil), bat_kw_rated, max_ch)
        p_dis_act = 0.0

    p_bat_act = p_dis_act - p_ch_act
    sim_eb_end = float(
        np.clip(
            sim_eb_start + (p_ch_act * 0.95 - p_dis_act / 0.95) * 0.25,
            0.20 * bat_kwh_rated,
            0.90 * bat_kwh_rated,
        )
    )
    soc_end_pct = (sim_eb_end / bat_kwh_rated) * 100.0 if bat_kwh_rated > 0 else 50.0
    soc_mid_pct = 0.5 * (soc_start_pct + soc_end_pct)

    # Sync true hardware state back into RT controller for step k + 1
    s["sim_eb_kwh"] = sim_eb_end
    s["rt_comp"].current_e_b = sim_eb_end
    s["rt_comp"].p_bat_prev = p_bat_act

    # Compute %Pmpp ceiling to match physical PV injection & guarantee zero re-injection
    p_pv_avail = float(pend["p_pv_avail"])
    p_local_sink = max(0.0, p_load_hil + p_ch_act - p_dis_act)
    p_pv_target = min(p_pv_hil, p_local_sink)
    if p_pv_avail > 0.05 and p_pv_target < p_pv_avail - 0.10:
        pct_pmpp = max(0.01, min(100.0, (p_pv_target / ctrl.pv_pmpp) * 100.0))
    else:
        pct_pmpp = 100.0

    # Analytical fallback if OpenDSS-G is offline
    p_pcc_dss = max(0.0, p_load_hil + p_ch_act - p_dis_act - p_pv_target)
    p_pv_dss = p_pv_target
    p_bat_dss = p_bat_act
    p_load_dss = p_load_hil

    # --- Step 2E: OpenDSS-G Stage 2 (+15.0m Actuate & stepIn) ---
    if s["dss_online"]:
        idx = s["idx"]
        # Scale Load.load_1 base kW by 1/m_load[k] so LoadShape multiplication yields exact p_load_hil
        m_ld_k = float(s["m_load"][k])
        if m_ld_k > 1e-4:
            ctrl.odg.sendCommand(f"Edit Load.load_1 kW={(p_load_hil / m_ld_k):.4f} pf={pf_load:.4f}")

        ctrl.odg.sendCommand(f"Storage.sto_0.%stored={soc_mid_pct:.4f}")
        if abs(p_bat_act) > 1e-4 and bat_kw_rated > 0:
            if p_bat_act > 0:
                pct_dis = min(100.0, (p_bat_act / bat_kw_rated) * 100.0)
                ctrl.odg.sendCommand(f"Edit Storage.sto_0 state=DISCHARGING %discharge={pct_dis:.4f}")
            else:
                pct_ch = min(100.0, (abs(p_bat_act) / bat_kw_rated) * 100.0)
                ctrl.odg.sendCommand(f"Edit Storage.sto_0 state=CHARGING %charge={pct_ch:.4f}")
        else:
            ctrl.odg.sendCommand("Storage.sto_0.state=IDLING")

        ctrl.odg.sendCommand(f"PVSystem.pv_1.%Pmpp={pct_pmpp:.4f}")
        s["prev_sim_sec"] = ctrl._advance_substep(s["prev_sim_sec"])

        lp = ctrl.odg.getLinesPowers()
        p_pcc_dss = _sum_3ph_term(lp, idx["line_pcc"], term=1)
        p_pv_dss = max(0.0, _sum_3ph_term(lp, idx["line_pv"], term=2))
        p_bat_dss = _sum_3ph_term(lp, idx["line_bat"], term=2)
        p_load_dss = abs(_sum_3ph_term(lp, idx["line_load"], term=2))

        vpu = ctrl.odg.getVoltsPU()
        s["v_pu"] = {
            "pcc": parse_float_token(vpu[idx["node_pcc"]]),
            "common": parse_float_token(vpu[idx["node_common"]]),
            "pv": parse_float_token(vpu[idx["node_pv"]]),
            "load": parse_float_token(vpu[idx["node_load"]]),
            "bat": parse_float_token(vpu[idx["node_bat"]]),
        }

    vi_set = pend["vi_set"]
    s["records"].append({
        "step": k,
        "hour": round(k * 0.25, 2),
        "V_A_set": vi_set[0], "V_B_set": vi_set[1], "V_C_set": vi_set[2],
        "I_A_set": vi_set[3], "I_B_set": vi_set[4], "I_C_set": vi_set[5],
        "V_A_meas": round(float(v_a), 4), "V_B_meas": round(float(v_b), 4), "V_C_meas": round(float(v_c), 4),
        "I_A_meas": round(float(i_a), 4), "I_B_meas": round(float(i_b), 4), "I_C_meas": round(float(i_c), 4),
        "P_PV_avail_kW": round(p_pv_avail, 4),
        "P_PV_dispatched_kW": round(p_pv_dss, 4),
        "P_curt_kW": round(max(0.0, p_pv_avail - p_pv_dss), 4),
        "P_load_kW": round(p_load_dss, 4),
        "P_bat_net_kW": round(p_bat_dss, 4),
        "SoC_pct": round(soc_end_pct, 4),
        "P_grid_pcc_kW": round(p_pcc_dss, 4),
        "V_common_pu": round(float(s["v_pu"]["common"]), 5),
        "V_pv_pu": round(float(s["v_pu"]["pv"]), 5),
        "V_load_pu": round(float(s["v_pu"]["load"]), 5),
        "V_bat_pu": round(float(s["v_pu"]["bat"]), 5),
    })

    return [float(round(p_pcc_dss, 4)), float(round(float(s["v_pu"]["common"]), 5)), float(round(soc_end_pct, 4))]


def step_opendss_feedback_array(vi_meas: list) -> list:
    """
    LabVIEW Python Node 2 (Array Convenience Wrapper):
      Accepts a single 1D Double array `[V_A, V_B, V_C, I_A, I_B, I_C]` (RMS)
      measured from Cinergia/FPGA, updates OpenDSS-G, executes `stepIn()`,
      and returns `[P_grid_pcc_kW, V_common_pu, SoC_end_pct]`.
    """
    return step_opendss_feedback(
        vi_meas[0], vi_meas[1], vi_meas[2],
        vi_meas[3], vi_meas[4], vi_meas[5],
    )


def close_hil() -> str:
    """
    PHASE 3 (After LabVIEW For-Loop):
      - Closes the OpenDSS-G DSTCP socket and exports `hil_sim_96step_{mode}.csv`.
    """
    if not _SESSION:
        return ""
    if _SESSION.get("dss_online") and _SESSION.get("ctrl") is not None:
        try:
            _SESSION["ctrl"].close()
        except Exception:
            pass

    mode = _SESSION.get("mode", "supermarket")
    csv_path = RESULTS_DSS_DIR / f"hil_sim_96step_{mode}.csv"
    df = pd.DataFrame(_SESSION.get("records", []))
    if not df.empty:
        df.to_csv(csv_path, index=False)
    _SESSION.clear()
    return str(csv_path)
