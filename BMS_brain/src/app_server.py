import os
import sys
import json
import socket
import subprocess
import threading
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import pandas as pd

# Paths
SRC_DIR = Path(__file__).parent.resolve()
ROOT_DIR = SRC_DIR.parent.resolve()
UI_DIR = SRC_DIR / "web_ui"
RESULTS_FORECAST_DIR = ROOT_DIR / "results_forecasting"
RESULTS_FORECAST_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_MPC_DIR = ROOT_DIR / "results_mpc"
RESULTS_MPC_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_RT_DIR = ROOT_DIR / "results_rt"
RESULTS_RT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DSS_DIR = ROOT_DIR / "results_opendss"
RESULTS_DSS_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import openDSSGTCP as dssTCP
from compare_dstcp_vs_hil import generate_dstcp_vs_hil_comparison

CASE_FOLDERS = {
    "supermarket": "OpenDSS-g-case-supermarket",
    "ev": "OpenDSS-g-case-ev-lidl",
    "caltech_ev": "OpenDSS-g-case-ev-caltech",
}

CASE_TITLES = {
    "supermarket": "Supermarket Facility",
    "ev": "Lidl Commercial EV",
    "caltech_ev": "Caltech Campus EV",
}

# Global state to keep track of running scripts
# Statuses: "idle", "running", "success", "warning", "error"
execution_state = {
    "pv_cleaner": {"status": "idle", "logs": "", "pid": None},
    "con_cleaner": {"status": "idle", "logs": "", "pid": None},
    "ev_cleaner": {"status": "idle", "logs": "", "pid": None},
    "battery_optimizer": {"status": "idle", "logs": "", "pid": None},
    "battery_optimizer_ev": {"status": "idle", "logs": "", "pid": None},
    "battery_optimizer_caltech": {"status": "idle", "logs": "", "pid": None},
    "forecast_pv": {"status": "idle", "logs": "", "pid": None},
    "forecast_con": {"status": "idle", "logs": "", "pid": None},
    "forecast_ev": {"status": "idle", "logs": "", "pid": None},
    "forecast_caltech": {"status": "idle", "logs": "", "pid": None},
    "forecast_all": {"status": "idle", "logs": "", "pid": None},
    "forecaster_tuning": {"status": "idle", "logs": "", "pid": None},
    "mpc_supermarket": {"status": "idle", "logs": "", "pid": None},
    "mpc_ev": {"status": "idle", "logs": "", "pid": None},
    "mpc_caltech": {"status": "idle", "logs": "", "pid": None},
    "rt_supermarket": {"status": "idle", "logs": "", "pid": None},
    "rt_ev": {"status": "idle", "logs": "", "pid": None},
    "rt_caltech": {"status": "idle", "logs": "", "pid": None},
    "rt_all": {"status": "idle", "logs": "", "pid": None},
    "opendss_supermarket": {"status": "idle", "logs": "", "pid": None},
    "opendss_ev": {"status": "idle", "logs": "", "pid": None},
    "opendss_caltech_ev": {"status": "idle", "logs": "", "pid": None},
    "opendss_all": {"status": "idle", "logs": "", "pid": None},
    "hil_sim_supermarket": {"status": "idle", "logs": "", "pid": None},
    "hil_sim_ev": {"status": "idle", "logs": "", "pid": None},
    "hil_sim_caltech_ev": {"status": "idle", "logs": "", "pid": None},
    "mpc_equations_tracker": {"status": "idle", "logs": "", "pid": None},
    "pipeline": {
        "status": "idle",
        "logs": "",
        "current_step": None,
        "steps": [],
        "completed_steps": [],
        "warning_message": "",
        "mode": "supermarket",
        "date": "2024-10-24",
        "pid": None,
    },
}

state_lock = threading.Lock()

# Mapping script identifiers to command argument lists
SCRIPT_COMMANDS = {
    "pv_cleaner": [sys.executable, "-u", str(SRC_DIR / "data_cleaner.py")],
    "con_cleaner": [sys.executable, "-u", str(SRC_DIR / "data_cleaner_con.py")],
    "ev_cleaner": [sys.executable, "-u", str(SRC_DIR / "data_cleaner_EV.py")],
    "battery_optimizer": [sys.executable, "-u", str(SRC_DIR / "battery_optimizer.py")],
    "battery_optimizer_ev": [sys.executable, "-u", str(SRC_DIR / "battery_optimizer.py"), "--with-ev"],
    "battery_optimizer_caltech": [sys.executable, "-u", str(SRC_DIR / "battery_optimizer.py"), "--mode", "caltech_ev"],
    "forecast_pv": [sys.executable, "-u", str(SRC_DIR / "forecaster_pv.py")],
    "forecast_con": [sys.executable, "-u", str(SRC_DIR / "forecaster_con.py")],
    "forecast_ev": [sys.executable, "-u", str(SRC_DIR / "forecaster_ev.py")],
    "forecast_caltech": [sys.executable, "-u", str(SRC_DIR / "forecaster_caltech.py")],
    "forecast_all": [sys.executable, "-u", str(SRC_DIR / "forecaster_engine.py"), "--target", "all", "--model", "compare"],
    "forecaster_tuning": [sys.executable, "-u", str(SRC_DIR / "forecaster_tuning.py"), "--target", "all", "--trials", "15"],
    "mpc_supermarket": [sys.executable, "-u", str(SRC_DIR / "mpc_supermarket.py")],
    "mpc_ev": [sys.executable, "-u", str(SRC_DIR / "mpc_ev.py")],
    "mpc_caltech": [sys.executable, "-u", str(SRC_DIR / "mpc_caltech.py")],
    "rt_supermarket": [sys.executable, "-u", str(SRC_DIR / "rt_supermarket.py")],
    "rt_ev": [sys.executable, "-u", str(SRC_DIR / "rt_ev.py")],
    "rt_caltech": [sys.executable, "-u", str(SRC_DIR / "rt_caltech.py")],
    "rt_all": [sys.executable, "-u", str(SRC_DIR / "rt_controller.py"), "--mode", "all"],
    "opendss_supermarket": [sys.executable, "-u", str(SRC_DIR / "opendss_dstcp_controller.py"), "--mode", "supermarket", "--source", "rt"],
    "opendss_ev": [sys.executable, "-u", str(SRC_DIR / "opendss_dstcp_controller.py"), "--mode", "ev", "--source", "rt"],
    "opendss_caltech_ev": [sys.executable, "-u", str(SRC_DIR / "opendss_dstcp_controller.py"), "--mode", "caltech_ev", "--source", "rt"],
    "opendss_all": [sys.executable, "-u", str(SRC_DIR / "opendss_dstcp_controller.py"), "--mode", "all", "--source", "rt"],
    "hil_sim_supermarket": [sys.executable, "-u", str(SRC_DIR / "labview_hil_simulator.py"), "--mode", "supermarket", "--source", "rt"],
    "hil_sim_ev": [sys.executable, "-u", str(SRC_DIR / "labview_hil_simulator.py"), "--mode", "ev", "--source", "rt"],
    "hil_sim_caltech_ev": [sys.executable, "-u", str(SRC_DIR / "labview_hil_simulator.py"), "--mode", "caltech_ev", "--source", "rt"],
    "mpc_equations_tracker": [sys.executable, "-u", str(SRC_DIR / "mpc_equations_tracker.py")],
}


def check_dstcp_server_online(host="127.0.0.1", port=6345, timeout=0.35) -> bool:
    """Checks if OpenDSS-G TCP Server (DSTCP) is listening on 127.0.0.1:6345."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def load_case_in_opendss_gui(mode: str, host="127.0.0.1", port=6345):
    """
    Compiles the selected case's Master.dss inside the running OpenDSS-G app via DSTCP
    and refreshes the GUI so the circuit matches the dashboard case.
    """
    folder = CASE_FOLDERS.get(mode)
    if not folder:
        return False, f"Unknown case '{mode}'."
    master_path = ROOT_DIR / folder / "Master.dss"
    if not master_path.exists():
        return False, f"Master.dss not found at {master_path}"
    if not check_dstcp_server_online(host, port):
        return False, (
            f"OpenDSS-G TCP Server ({host}:{port}) is OFFLINE. "
            "Open the OpenDSS-G desktop app and enable its DSTCP TCP Server, then retry."
        )

    odg = dssTCP.OpenDSSGTCP(host, port)
    try:
        odg.startTCPConnection()
        odg.sendCommand(f'compile "{master_path}"')
        odg.RefreshGUI()
        return True, f"Loaded {CASE_TITLES.get(mode, mode)} ({master_path.name}) into OpenDSS-G."
    except Exception as exc:
        return False, f"Failed to send compile command to OpenDSS-G: {exc}"
    finally:
        try:
            odg.closeTCPConnection()
        except Exception:
            pass


def build_pre_hil_status(mode: str) -> dict:
    """Checks readiness of all artifacts before LabVIEW/Cinergia HIL execution."""
    if mode not in CASE_FOLDERS:
        mode = "supermarket"

    tcp_online = check_dstcp_server_online("127.0.0.1", 6345)

    sizing_info = None
    sizing_path = SRC_DIR / "battery_sizing_results.json"
    if sizing_path.exists():
        try:
            with open(sizing_path, "r", encoding="utf-8") as sf:
                sdata = json.load(sf)
            if mode in sdata:
                sizing_info = sdata[mode]
        except Exception:
            pass

    mpc_csv = RESULTS_MPC_DIR / f"mpc_timeseries_{mode}.csv"
    mpc_json = RESULTS_MPC_DIR / f"mpc_metrics_{mode}.json"
    rt_json = RESULTS_RT_DIR / f"rt_metrics_{mode}.json"
    dss_json = RESULTS_DSS_DIR / f"dstcp_metrics_{mode}.json"
    loadshape_dss = ROOT_DIR / CASE_FOLDERS[mode] / "LoadShape.dss"
    hil_csv = RESULTS_DSS_DIR / f"hil_sim_96step_{mode}.csv"
    hil_png = RESULTS_DSS_DIR / f"hil_sim_96step_{mode}.png"
    hil_lv_csv = RESULTS_DSS_DIR / f"hil_labview_96step_{mode}.csv"
    hil_lv_steps = 0
    if hil_lv_csv.exists():
        try:
            hil_lv_steps = int(len(pd.read_csv(hil_lv_csv)))
        except Exception:
            hil_lv_steps = 0

    mpc_date = None
    if mpc_json.exists():
        try:
            with open(mpc_json, "r", encoding="utf-8") as f:
                mpc_date = json.load(f).get("date")
        except Exception:
            pass

    rt_date = None
    if rt_json.exists():
        try:
            with open(rt_json, "r", encoding="utf-8") as f:
                rt_date = json.load(f).get("date")
        except Exception:
            pass

    dss_date = None
    if dss_json.exists():
        try:
            with open(dss_json, "r", encoding="utf-8") as f:
                dss_date = json.load(f).get("date")
        except Exception:
            pass

    hil_summary = None
    if hil_csv.exists():
        try:
            df = pd.read_csv(hil_csv)
            if not df.empty and "I_A_set" in df.columns:
                max_i_a = float(df["I_A_set"].abs().max())
                max_i_b = float(df["I_B_set"].abs().max())
                max_i_c = float(df["I_C_set"].abs().max())
                max_i_all = max(max_i_a, max_i_b, max_i_c)
                rec_scale = (44.0 * 0.90) / max_i_all if max_i_all > 0 else 1.0
                min_pcc = float(df["P_grid_pcc_kW"].min())
                hil_summary = {
                    "steps": int(len(df)),
                    "max_i_a": round(max_i_a, 2),
                    "max_i_b": round(max_i_b, 2),
                    "max_i_c": round(max_i_c, 2),
                    "recommended_scale_k_i": round(rec_scale, 4),
                    "universal_safe_scale_k_i": 0.125,
                    "min_pcc_kw": round(min_pcc, 4),
                    "zero_reinjection_passed": bool(min_pcc >= -0.05),
                    "grid_import_kwh": round(float(df["P_grid_pcc_kW"].clip(lower=0).sum() * 0.25), 2),
                    "curtailed_kwh": round(float(df["P_curt_kW"].sum() * 0.25), 2),
                    "final_soc_pct": round(float(df["SoC_pct"].iloc[-1]), 2),
                    "plot_available": hil_png.exists(),
                }
        except Exception:
            pass

    return {
        "mode": mode,
        "title": CASE_TITLES.get(mode, mode),
        "tcp_online": tcp_online,
        "sizing": sizing_info,
        "dates": {
            "mpc": mpc_date,
            "rt": rt_date,
            "opendss": dss_date,
        },
        "ready": {
            "sizing": sizing_info is not None,
            "forecast": (RESULTS_FORECAST_DIR / "forecast_metrics.json").exists(),
            "mpc": mpc_csv.exists() and mpc_json.exists(),
            "rt": rt_json.exists(),
            "opendss": dss_json.exists(),
            "loadshape": loadshape_dss.exists(),
            "hil_sim": hil_csv.exists(),
            "hil_labview": hil_lv_csv.exists() and hil_lv_steps > 0,
        },
        "hil_labview_steps": hil_lv_steps,
        "hil_sim_summary": hil_summary,
    }


def run_script_thread(script_key, on_complete=None, custom_cmd=None):
    """Executes a single script, capturing logs line-by-line."""
    cmd = custom_cmd if custom_cmd else SCRIPT_COMMANDS.get(script_key)
    if not cmd:
        with state_lock:
            execution_state[script_key]["status"] = "error"
            execution_state[script_key]["logs"] = f"Error: No command defined for {script_key}\n"
        if on_complete:
            on_complete(False)
        return

    with state_lock:
        execution_state[script_key]["status"] = "running"
        execution_state[script_key]["logs"] = (
            f"=== Starting execution of {script_key} ===\n"
            f"Command: {' '.join(cmd)}\n\n"
        )

    try:
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        process = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            bufsize=1,
        )

        with state_lock:
            execution_state[script_key]["pid"] = process.pid

        for line in iter(process.stdout.readline, ""):
            with state_lock:
                execution_state[script_key]["logs"] += line

        process.stdout.close()
        return_code = process.wait()

        with state_lock:
            execution_state[script_key]["pid"] = None
            if return_code == 0:
                execution_state[script_key]["status"] = "success"
                execution_state[script_key]["logs"] += "\n=== Execution completed successfully (Exit Code 0) ===\n"
                success = True
            else:
                execution_state[script_key]["status"] = "error"
                execution_state[script_key]["logs"] += f"\n=== Execution failed with exit code {return_code} ===\n"
                success = False

        if on_complete:
            on_complete(success)

    except Exception as e:
        with state_lock:
            execution_state[script_key]["status"] = "error"
            execution_state[script_key]["logs"] += f"\nException during execution: {e}\n"
            execution_state[script_key]["pid"] = None
        if on_complete:
            on_complete(False)


def run_pre_hil_pipeline_thread(
    mode="supermarket",
    selected_date=None,
    include_offline=False,
    opendss_source="rt",
):
    """
    Runs the sequential Pre-HIL pipeline for the chosen case and date:
      - Default (`include_offline=False`): MPC -> 4-Layer RT -> OpenDSS-G (DSTCP)
      - Full (`include_offline=True`): Data Cleaning -> Sizing -> Forecasting -> MPC -> RT -> OpenDSS-G

    Before running OpenDSS-G, verifies DSTCP 127.0.0.1:6345 is online. If offline,
    stops cleanly with a 'warning' status instead of crashing so the user can open OpenDSS-G
    or continue to Step 6 (offline Loopback Simulator).
    """
    if mode not in CASE_FOLDERS:
        mode = "supermarket"

    suffix_mpc_rt = "caltech" if mode == "caltech_ev" else mode
    sizing_key = (
        "battery_optimizer"
        if mode == "supermarket"
        else ("battery_optimizer_ev" if mode == "ev" else "battery_optimizer_caltech")
    )
    forecast_asset_key = (
        "forecast_con"
        if mode == "supermarket"
        else ("forecast_ev" if mode == "ev" else "forecast_caltech")
    )

    plan = []
    if include_offline:
        plan.append(("step1_data", "pv_cleaner", list(SCRIPT_COMMANDS["pv_cleaner"])))
        if mode == "supermarket":
            plan.append(("step1_data", "con_cleaner", list(SCRIPT_COMMANDS["con_cleaner"])))
        elif mode == "ev":
            plan.append(("step1_data", "ev_cleaner", list(SCRIPT_COMMANDS["ev_cleaner"])))
        plan.append(("step1_sizing", sizing_key, list(SCRIPT_COMMANDS[sizing_key])))
        plan.append(("step2_forecast", "forecast_pv", list(SCRIPT_COMMANDS["forecast_pv"])))
        plan.append(("step2_forecast", forecast_asset_key, list(SCRIPT_COMMANDS[forecast_asset_key])))

    mpc_key = f"mpc_{suffix_mpc_rt}"
    rt_key = f"rt_{suffix_mpc_rt}"
    dss_key = f"opendss_{mode}"

    mpc_cmd = list(SCRIPT_COMMANDS[mpc_key])
    rt_cmd = list(SCRIPT_COMMANDS[rt_key])
    dss_cmd = [
        sys.executable, "-u",
        str(SRC_DIR / "opendss_dstcp_controller.py"),
        "--mode", mode,
        "--source", opendss_source if opendss_source in ("rt", "mpc", "loadshape") else "rt",
    ]
    if selected_date:
        mpc_cmd.extend(["--date", selected_date])
        rt_cmd.extend(["--date", selected_date])
        dss_cmd.extend(["--date", selected_date])

    plan.append(("step3_mpc", mpc_key, mpc_cmd))
    plan.append(("step4_rt", rt_key, rt_cmd))
    plan.append(("step5_opendss", dss_key, dss_cmd))

    step_ids = [s[0] for s in plan]

    with state_lock:
        execution_state["pipeline"].update({
            "status": "running",
            "logs": (
                f"=== Starting Pre-HIL Pipeline [{CASE_TITLES.get(mode, mode)}] ===\n"
                f"Date: {selected_date or 'Default (2024-10-24)'} | "
                f"Scope: {'Full Cold-Start (Steps 1-5)' if include_offline else 'Fast Operational (MPC -> RT -> OpenDSS-G)'}\n"
            ),
            "current_step": step_ids[0],
            "steps": step_ids,
            "completed_steps": [],
            "warning_message": "",
            "mode": mode,
            "date": selected_date or "2024-10-24",
            "pid": None,
        })

    def log_to_pipeline(msg):
        with state_lock:
            execution_state["pipeline"]["logs"] += msg

    for i, (stage_id, script_key, cmd) in enumerate(plan):
        with state_lock:
            execution_state["pipeline"]["current_step"] = stage_id

        # Check OpenDSS-G TCP server right before Step 5
        if stage_id == "step5_opendss" and not check_dstcp_server_online("127.0.0.1", 6345):
            warn_msg = (
                "MPC & 4-Layer RT completed successfully! Stopped before Step 5 (OpenDSS-G) "
                "because DSTCP Server (127.0.0.1:6345) is OFFLINE. Open OpenDSS-G, enable TCP Server, "
                "then run Step 5 — or proceed to Step 6 (Offline Loopback Simulator)."
            )
            log_to_pipeline(f"\n[WARNING] {warn_msg}\n")
            with state_lock:
                execution_state["pipeline"]["status"] = "warning"
                execution_state["pipeline"]["warning_message"] = warn_msg
                execution_state["pipeline"]["pid"] = None
            return

        log_to_pipeline(f"\n[Step {i+1}/{len(plan)}] Running {script_key}...\n")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        try:
            process = subprocess.Popen(
                cmd,
                cwd=str(ROOT_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                bufsize=1,
            )

            with state_lock:
                execution_state["pipeline"]["pid"] = process.pid
                if script_key in execution_state:
                    execution_state[script_key]["status"] = "running"

            for line in iter(process.stdout.readline, ""):
                log_to_pipeline(f"[{script_key}] {line}")

            process.stdout.close()
            return_code = process.wait()

            if return_code != 0:
                log_to_pipeline(f"\n[ERROR] Pipeline aborted. {script_key} failed with exit code {return_code}.\n")
                with state_lock:
                    execution_state["pipeline"]["status"] = "error"
                    execution_state["pipeline"]["pid"] = None
                    if script_key in execution_state:
                        execution_state[script_key]["status"] = "error"
                return

            with state_lock:
                execution_state["pipeline"]["completed_steps"].append(stage_id)
                if script_key in execution_state:
                    execution_state[script_key]["status"] = "success"

        except Exception as e:
            log_to_pipeline(f"\n[ERROR] Pipeline aborted. Exception in {script_key}: {e}\n")
            with state_lock:
                execution_state["pipeline"]["status"] = "error"
                execution_state["pipeline"]["pid"] = None
                if script_key in execution_state:
                    execution_state[script_key]["status"] = "error"
            return

    log_to_pipeline("\n=== Pre-HIL Pipeline Executed Successfully! Ready for Step 6 (LabVIEW/Cinergia HIL) ===\n")
    with state_lock:
        execution_state["pipeline"]["status"] = "success"
        execution_state["pipeline"]["current_step"] = None
        execution_state["pipeline"]["pid"] = None


class BMSDashboardHTTPHandler(BaseHTTPRequestHandler):
    """Custom HTTP Handler to serve dashboard files and handle APIs."""

    def log_message(self, format, *args):
        # Suppress noisy polling logs for cleaner terminal output
        if args and isinstance(args[0], str) and ("/api/status" in args[0] or "/api/logs" in args[0]):
            return
        super().log_message(format, *args)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def _send_json(self, payload, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        if path == "/api/status":
            with state_lock:
                snap = {
                    k: {fk: fv for fk, fv in v.items() if fk != "logs"}
                    for k, v in execution_state.items()
                }
                snap["_tcp_online"] = check_dstcp_server_online("127.0.0.1", 6345)
            self._send_json(snap)
            return

        elif path == "/api/logs":
            query = urllib.parse.parse_qs(parsed_url.query)
            script = query.get("script", [None])[0]
            if script in execution_state:
                with state_lock:
                    response = {
                        "status": execution_state[script]["status"],
                        "logs": execution_state[script]["logs"],
                    }
                    if "current_step" in execution_state[script]:
                        response["current_step"] = execution_state[script]["current_step"]
                        response["warning_message"] = execution_state[script].get("warning_message", "")
                self._send_json(response)
            else:
                self.send_error(400, "Invalid script name")
            return

        elif path == "/api/pre_hil_status":
            query = urllib.parse.parse_qs(parsed_url.query)
            mode = query.get("mode", ["supermarket"])[0]
            self._send_json(build_pre_hil_status(mode))
            return

        elif path == "/api/compare/metrics":
            query = urllib.parse.parse_qs(parsed_url.query)
            mode = query.get("mode", ["supermarket"])[0]
            mf = RESULTS_DSS_DIR / f"comparison_metrics_{mode}.json"
            if mf.exists():
                with open(mf, "r", encoding="utf-8") as f:
                    self._send_json(json.load(f))
            else:
                self._send_json({})
            return

        elif path == "/api/sizing/metrics":
            sizing_path = SRC_DIR / "battery_sizing_results.json"
            if sizing_path.exists():
                with open(sizing_path, "r", encoding="utf-8") as sf:
                    self._send_json(json.load(sf))
            else:
                self._send_json({})
            return

        elif path == "/api/forecast/metrics":
            metrics_file = RESULTS_FORECAST_DIR / "forecast_metrics.json"
            if metrics_file.exists():
                with open(metrics_file, "r", encoding="utf-8") as mf:
                    self._send_json(json.load(mf))
            else:
                self._send_json({})
            return

        elif path == "/api/mpc/metrics":
            query = urllib.parse.parse_qs(parsed_url.query)
            mode = query.get("mode", [None])[0]
            if mode:
                mf = RESULTS_MPC_DIR / f"mpc_metrics_{mode}.json"
                if mf.exists():
                    with open(mf, "r", encoding="utf-8") as f:
                        self._send_json(json.load(f))
                    return
            all_metrics = {}
            for m in ["supermarket", "ev", "caltech_ev"]:
                mf = RESULTS_MPC_DIR / f"mpc_metrics_{m}.json"
                if mf.exists():
                    try:
                        with open(mf, "r", encoding="utf-8") as f:
                            all_metrics[m] = json.load(f)
                    except Exception:
                        pass
            self._send_json(all_metrics)
            return

        elif path == "/api/rt/metrics":
            query = urllib.parse.parse_qs(parsed_url.query)
            mode = query.get("mode", [None])[0]
            if mode:
                mf = RESULTS_RT_DIR / f"rt_metrics_{mode}.json"
                if mf.exists():
                    with open(mf, "r", encoding="utf-8") as f:
                        self._send_json(json.load(f))
                    return
            all_metrics = {}
            for m in ["supermarket", "ev", "caltech_ev"]:
                mf = RESULTS_RT_DIR / f"rt_metrics_{m}.json"
                if mf.exists():
                    try:
                        with open(mf, "r", encoding="utf-8") as f:
                            all_metrics[m] = json.load(f)
                    except Exception:
                        pass
            self._send_json(all_metrics)
            return

        elif path == "/api/opendss/metrics":
            all_metrics = {
                "tcp_online": check_dstcp_server_online("127.0.0.1", 6345),
                "cases": {},
            }
            for m in ["supermarket", "ev", "caltech_ev"]:
                mf = RESULTS_DSS_DIR / f"dstcp_metrics_{m}.json"
                if mf.exists():
                    try:
                        with open(mf, "r", encoding="utf-8") as f:
                            all_metrics["cases"][m] = json.load(f)
                    except Exception:
                        pass
            self._send_json(all_metrics)
            return

        elif path == "/api/mpc/equations":
            all_metrics = {}
            for m in ["supermarket", "ev", "caltech_ev"]:
                mf = RESULTS_MPC_DIR / f"mpc_equations_summary_{m}.json"
                if mf.exists():
                    try:
                        with open(mf, "r", encoding="utf-8") as f:
                            all_metrics[m] = json.load(f)
                    except Exception:
                        pass
            self._send_json(all_metrics)
            return

        elif path == "/api/tuning/results":
            tf = RESULTS_FORECAST_DIR / "tuning_comparison_summary.json"
            if tf.exists():
                with open(tf, "r", encoding="utf-8") as f:
                    self._send_json(json.load(f))
            else:
                self._send_json({})
            return

        elif path.startswith("/api/plots/"):
            plot_name = os.path.basename(path.replace("/api/plots/", ""))
            plot_files = {
                "data_cleaner_results.png": SRC_DIR / "data_cleaner_results.png",
                "data_cleaner_con_results.png": SRC_DIR / "data_cleaner_con_results.png",
                "data_cleaner_EV_results.png": SRC_DIR / "data_cleaner_EV_results.png",
                "optimization_results.png": SRC_DIR / "optimization_results.png",
                "optimization_results_ev.png": SRC_DIR / "optimization_results_ev.png",
                "optimization_results_caltech.png": SRC_DIR / "optimization_results_caltech.png",
                "forecast_pv.png": RESULTS_FORECAST_DIR / "forecast_pv.png",
                "forecast_con.png": RESULTS_FORECAST_DIR / "forecast_con.png",
                "forecast_ev.png": RESULTS_FORECAST_DIR / "forecast_ev.png",
                "forecast_caltech.png": RESULTS_FORECAST_DIR / "forecast_caltech.png",
                "forecast_scorecard.png": RESULTS_FORECAST_DIR / "forecast_scorecard.png",
                "tuning_comparison_dashboard.png": RESULTS_FORECAST_DIR / "tuning_comparison_dashboard.png",
                "tuning_overlay_pv.png": RESULTS_FORECAST_DIR / "tuning_overlay_pv.png",
                "tuning_overlay_con.png": RESULTS_FORECAST_DIR / "tuning_overlay_con.png",
                "tuning_overlay_ev.png": RESULTS_FORECAST_DIR / "tuning_overlay_ev.png",
                "tuning_overlay_caltech.png": RESULTS_FORECAST_DIR / "tuning_overlay_caltech.png",
                "mpc_schedule_supermarket.png": RESULTS_MPC_DIR / "mpc_schedule_supermarket.png",
                "mpc_schedule_ev.png": RESULTS_MPC_DIR / "mpc_schedule_ev.png",
                "mpc_schedule_caltech_ev.png": RESULTS_MPC_DIR / "mpc_schedule_caltech_ev.png",
                "rt_schedule_supermarket.png": RESULTS_RT_DIR / "rt_schedule_supermarket.png",
                "rt_schedule_ev.png": RESULTS_RT_DIR / "rt_schedule_ev.png",
                "rt_schedule_caltech_ev.png": RESULTS_RT_DIR / "rt_schedule_caltech_ev.png",
                "horizon_comparison.png": RESULTS_RT_DIR / "horizon_comparison.png",
                "mpc_equations_dashboard_supermarket.png": RESULTS_MPC_DIR / "mpc_equations_dashboard_supermarket.png",
                "mpc_equations_dashboard_caltech_ev.png": RESULTS_MPC_DIR / "mpc_equations_dashboard_caltech_ev.png",
                "mpc_equations_dashboard_ev.png": RESULTS_MPC_DIR / "mpc_equations_dashboard_ev.png",
                "mpc_equations_comparison.png": RESULTS_MPC_DIR / "mpc_equations_comparison.png",
                "dstcp_classic_4figs_supermarket.png": RESULTS_DSS_DIR / "dstcp_classic_4figs_supermarket.png",
                "dstcp_96step_supermarket.png": RESULTS_DSS_DIR / "dstcp_96step_supermarket.png",
                "dstcp_classic_4figs_ev.png": RESULTS_DSS_DIR / "dstcp_classic_4figs_ev.png",
                "dstcp_96step_ev.png": RESULTS_DSS_DIR / "dstcp_96step_ev.png",
                "dstcp_classic_4figs_caltech_ev.png": RESULTS_DSS_DIR / "dstcp_classic_4figs_caltech_ev.png",
                "dstcp_96step_caltech_ev.png": RESULTS_DSS_DIR / "dstcp_96step_caltech_ev.png",
                "hil_sim_96step_supermarket.png": RESULTS_DSS_DIR / "hil_sim_96step_supermarket.png",
                "hil_sim_96step_ev.png": RESULTS_DSS_DIR / "hil_sim_96step_ev.png",
                "hil_sim_96step_caltech_ev.png": RESULTS_DSS_DIR / "hil_sim_96step_caltech_ev.png",
                "comparison_dstcp_vs_hil_supermarket.png": RESULTS_DSS_DIR / "comparison_dstcp_vs_hil_supermarket.png",
                "comparison_dstcp_vs_hil_ev.png": RESULTS_DSS_DIR / "comparison_dstcp_vs_hil_ev.png",
                "comparison_dstcp_vs_hil_caltech_ev.png": RESULTS_DSS_DIR / "comparison_dstcp_vs_hil_caltech_ev.png",
            }
            file_path = plot_files.get(plot_name)
            if file_path and file_path.exists():
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.end_headers()
                with open(file_path, "rb") as img_f:
                    self.wfile.write(img_f.read())
            else:
                self.send_error(404, "Plot image not found")
            return

        else:
            ui_file = UI_DIR / "index.html" if path in ("/", "") else UI_DIR / path.lstrip("/")
            is_relative = False
            try:
                ui_file.resolve().relative_to(UI_DIR.resolve())
                is_relative = True
            except ValueError:
                pass

            if ui_file.exists() and is_relative:
                content_types = {
                    ".html": "text/html",
                    ".css": "text/css",
                    ".js": "application/javascript",
                    ".png": "image/png",
                    ".svg": "image/svg+xml",
                    ".json": "application/json",
                }
                content_type = content_types.get(ui_file.suffix.lower(), "text/plain")
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.end_headers()
                with open(ui_file, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404, f"File not found: {path}")

    def do_POST(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        length = int(self.headers.get("content-length", 0))
        body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"

        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            self.send_error(400, "Bad JSON format")
            return

        # --- API: Load specific case in running OpenDSS-G app via DSTCP ---
        if path == "/api/opendss/load_case":
            mode = data.get("mode", "supermarket")
            ok, msg = load_case_in_opendss_gui(mode)
            self._send_json({"ok": ok, "message": msg}, status=200 if ok else 503)
            return

        # --- API: Generate DSTCP vs. LabVIEW HIL Comparison Graphs & Metrics ---
        if path == "/api/compare/dstcp_hil":
            mode = data.get("mode", "supermarket")
            try:
                metrics = generate_dstcp_vs_hil_comparison(mode)
                self._send_json({"ok": True, "metrics": metrics}, status=200)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        # --- API: Run Script or Pre-HIL Pipeline ---
        if path == "/api/run":
            script = data.get("script")
            selected_date = data.get("date")
            selected_date = selected_date.strip() if isinstance(selected_date, str) and selected_date.strip() else None

            with state_lock:
                is_running = any(execution_state[k]["status"] == "running" for k in execution_state)

            if is_running:
                self._send_json({"error": "Another script or pipeline is already running."}, status=400)
                return

            if script in ("pipeline", "pre_hil_pipeline"):
                mode = data.get("mode", "supermarket")
                include_offline = bool(data.get("include_offline", False))
                opendss_source = data.get("opendss_source", "rt")
                t = threading.Thread(
                    target=run_pre_hil_pipeline_thread,
                    args=(mode, selected_date, include_offline, opendss_source),
                    daemon=True,
                )
                t.start()
                self._send_json({"message": f"Pre-HIL pipeline started for {mode}"})
                return

            if script in SCRIPT_COMMANDS:
                custom_cmd = None
                if script.startswith("opendss_"):
                    if not check_dstcp_server_online("127.0.0.1", 6345):
                        self._send_json(
                            {
                                "error": (
                                    "OpenDSS-G TCP Server (127.0.0.1:6345) is OFFLINE. "
                                    "Please open OpenDSS-G and enable TCP Server before running Step 5."
                                )
                            },
                            status=503,
                        )
                        return
                    target_mode = script.replace("opendss_", "")
                    source = data.get("source", "rt")
                    if source not in ("loadshape", "rt", "mpc"):
                        source = "rt"
                    custom_cmd = [
                        sys.executable, "-u",
                        str(SRC_DIR / "opendss_dstcp_controller.py"),
                        "--mode", target_mode,
                        "--source", source,
                    ]
                    if selected_date:
                        custom_cmd.extend(["--date", selected_date])
                    if bool(data.get("no_compile", False)):
                        custom_cmd.append("--no-compile")
                    if bool(data.get("show_plots", False)):
                        custom_cmd.append("--show-plots")

                elif script.startswith("hil_sim_"):
                    target_mode = script.replace("hil_sim_", "")
                    source = data.get("source", "rt")
                    use_opendss = bool(data.get("use_opendss", False))
                    noise_pct = float(data.get("noise_pct", 0.0))
                    if use_opendss and not check_dstcp_server_online("127.0.0.1", 6345):
                        self._send_json(
                            {
                                "error": (
                                    "Live OpenDSS-G mode selected, but DSTCP 127.0.0.1:6345 is OFFLINE. "
                                    "Either enable TCP in OpenDSS-G or uncheck 'Use Live OpenDSS-G'."
                                )
                            },
                            status=503,
                        )
                        return
                    custom_cmd = [
                        sys.executable, "-u",
                        str(SRC_DIR / "labview_hil_simulator.py"),
                        "--mode", target_mode,
                        "--source", source if source in ("rt", "mpc") else "rt",
                        "--noise-pct", f"{noise_pct:.2f}",
                    ]
                    if selected_date:
                        custom_cmd.extend(["--start-date", selected_date])
                    if not use_opendss:
                        custom_cmd.append("--no-opendss")

                elif (script.startswith("mpc_") or script.startswith("rt_")) and script != "mpc_equations_tracker":
                    custom_cmd = list(SCRIPT_COMMANDS[script])
                    if selected_date:
                        custom_cmd.extend(["--date", selected_date])

                t = threading.Thread(target=run_script_thread, args=(script, None, custom_cmd), daemon=True)
                t.start()
                self._send_json({"message": f"Script {script} started"})
                return

            self.send_error(400, f"Unsupported script: {script}")
            return

        self.send_error(404)


def run_server(port=8050):
    UI_DIR.mkdir(parents=True, exist_ok=True)
    server_address = ("", port)
    httpd = HTTPServer(server_address, BMSDashboardHTTPHandler)
    print("\n========================================================")
    print("[INFO] BMS Brain Dashboard server started successfully!")
    print(f"[INFO] Access URL: http://localhost:{port}/")
    print("========================================================\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard server...")
        httpd.server_close()


if __name__ == "__main__":
    port = 8050
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass
    run_server(port)
