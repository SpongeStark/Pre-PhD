import sys
import argparse
import pulp
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from rte_wholesale_market import RTEWholesaleMarketClient

# ==========================================
# 0. ARGUMENT PARSING
# ==========================================
parser = argparse.ArgumentParser(description="Battery Sizing & Operation Optimizer")
parser.add_argument(
    "--mode",
    choices=["supermarket", "ev", "caltech_ev"],
    default="supermarket",
    help="Optimization target: 'supermarket' (c_gen), 'ev' (Lidl c_ev only), or 'caltech_ev' (Caltech ACN-Data only)"
)
parser.add_argument(
    "--with-ev",
    action="store_true",
    default=False,
    help="Alias to run in EV chargers only mode (--mode ev)"
)
args = parser.parse_args()
mode = "ev" if args.with_ev else args.mode

# ==========================================
# 1. PARAMETERS & REAL DATA LOADING
# ==========================================

root_proj = Path(__file__).parent.parent
pv_data_path = root_proj / "data/master_dataset.parquet"
con_data_path = root_proj / "data/master_dataset_con.parquet"
ev_data_path = root_proj / "data/master_dataset_ev.parquet"
caltech_data_path = root_proj / "data/master_dataset_caltech_ev.parquet"

if mode == "caltech_ev":
    print("Loading real PV and Caltech ACN EV Charging data (CALTECH EV ONLY)...")
    if not caltech_data_path.exists():
        raise FileNotFoundError(f"Caltech EV dataset not found at {caltech_data_path}")
    df_pv = pd.read_parquet(pv_data_path)
    df_caltech = pd.read_parquet(caltech_data_path)

    df_pv = df_pv[df_pv['Date'].dt.year == 2022]
    df_caltech = df_caltech[df_caltech['Date'].dt.year == 2022]

    df = pd.merge(df_pv, df_caltech[['Date', 'c_ev']], on='Date', how='inner')
    df = df.sort_values(by='Date').reset_index(drop=True)

    df['c_ev'] = df['c_ev'].fillna(0)
    load_profile = df['c_ev'].values

    print("\n[MODE: CALTECH EV ONLY] Optimizing battery sizing for Caltech EV campus chargers only...")
    print("--- CALTECH EV DEMAND PROFILE SUMMARY (2022 Projection) ---")
    print(f"  - Target Profile:   Caltech EV Chargers ({caltech_data_path.name})")
    print(f"  - Caltech EV Load:  Mean = {df['c_ev'].mean():.2f} kW, Max = {df['c_ev'].max():.2f} kW, Total = {(df['c_ev'].sum() * 0.25):,.1f} kWh")

elif mode == "ev":
    print("Loading real PV and EV Charging data (EV CHARGERS ONLY)...")
    if not ev_data_path.exists():
        raise FileNotFoundError(f"EV dataset not found at {ev_data_path}")
    df_pv = pd.read_parquet(pv_data_path)
    df_ev = pd.read_parquet(ev_data_path)

    df_pv = df_pv[df_pv['Date'].dt.year == 2022]
    df_ev = df_ev[df_ev['Date'].dt.year == 2022]

    df = pd.merge(df_pv, df_ev[['Date', 'c_ev']], on='Date', how='inner')
    df = df.sort_values(by='Date').reset_index(drop=True)

    df['c_ev'] = df['c_ev'].fillna(0)
    load_profile = df['c_ev'].values

    print("\n[MODE: EV CHARGERS ONLY] Optimizing battery sizing for EV charging stations only (c_ev)...")
    print("--- EV DEMAND PROFILE SUMMARY (2022) ---")
    print(f"  - Target Profile:   EV Chargers Only ({ev_data_path.name})")
    print(f"  - EV Charging Load: Mean = {df['c_ev'].mean():.2f} kW, Max = {df['c_ev'].max():.2f} kW, Total = {(df['c_ev'].sum() * 0.25):,.1f} kWh")
else:
    print("Loading real PV and Supermarket Consumption data (SUPERMARKET ONLY)...")
    if not con_data_path.exists():
        raise FileNotFoundError(f"Consumption dataset not found at {con_data_path}")
    df_pv = pd.read_parquet(pv_data_path)
    df_con = pd.read_parquet(con_data_path)

    df_pv = df_pv[df_pv['Date'].dt.year == 2022]
    df_con = df_con[df_con['Date'].dt.year == 2022]

    df = pd.merge(df_pv, df_con[['Date', 'c_gen']], on='Date', how='inner')
    df = df.sort_values(by='Date').reset_index(drop=True)

    df['c_gen'] = df['c_gen'].fillna(0)
    load_profile = df['c_gen'].values

    print("\n[MODE: SUPERMARKET BASE ONLY] Optimizing battery sizing for supermarket consumption only (c_gen)...")
    print("--- SUPERMARKET DEMAND PROFILE SUMMARY (2022) ---")
    print(f"  - Target Profile:   Supermarket Base ({con_data_path.name})")
    print(f"  - Supermarket Load: Mean = {df['c_gen'].mean():.2f} kW, Max = {df['c_gen'].max():.2f} kW, Total = {(df['c_gen'].sum() * 0.25):,.1f} kWh")

# Time parameters
T = len(df) # Full year 2022
dt = 0.25 # 15 minutes time step
time_steps = range(T)

# Extract Profiles
pv_profile = df['PV'].fillna(0).values

# Electricity Tariff (2022 Historic RTE/EPEX Spot Market Prices + Taxes & TURPE)
print("\nFetching historic 2022 wholesale energy prices (EPEX Spot France)...")
min_date = df['Date'].min()
max_date = df['Date'].max()

try:
    client = RTEWholesaleMarketClient()
    # Fetch/load historical 2022 prices matching the dataset date range
    df_prices = client.fetch_wholesale_prices(min_date, max_date + pd.Timedelta(minutes=15))
    
    if not df_prices.empty and 'total_price_eur_kwh' in df_prices.columns:
        # Parse timestamp to match local dataset
        df_prices['Date'] = pd.to_datetime(df_prices['start_time']).dt.tz_localize(None)
        
        # Avoid column collisions if re-run
        for col in ['total_price_eur_kwh', 'price_eur_kwh', 'turpe_eur_kwh', 'accise_eur_kwh']:
            if col in df.columns:
                df = df.drop(columns=[col])
                
        # Merge prices onto 15-minute dataset timestamps via nearest interpolation
        df = pd.merge_asof(
            df.sort_values('Date'), 
            df_prices[['Date', 'total_price_eur_kwh', 'price_eur_kwh', 'turpe_eur_kwh', 'accise_eur_kwh']].sort_values('Date'), 
            on='Date', 
            direction='nearest'
        )
        tariff_profile = df['total_price_eur_kwh'].fillna(0.15).values
        print(f"Successfully loaded {len(df_prices)} 2022 historical price records.")
        print(f"2022 Total Tariff Stats (Wholesale + Accise + TURPE):")
        print(f"  - Min  : {tariff_profile.min():.4f} €/kWh")
        print(f"  - Max  : {tariff_profile.max():.4f} €/kWh")
        print(f"  - Mean : {tariff_profile.mean():.4f} €/kWh")
    else:
        print("Could not retrieve 2022 price data. Falling back to synthetic Time-of-Use tariff.")
        hours = df['Date'].dt.hour
        tariff_profile = np.where((hours >= 16) & (hours <= 21), 0.25, 0.15)
except Exception as e:
    print(f"Failed to fetch 2022 prices ({e}). Falling back to synthetic Time-of-Use tariff.")
    hours = df['Date'].dt.hour
    tariff_profile = np.where((hours >= 16) & (hours <= 21), 0.25, 0.15)


# Economic Parameters (Sourced from the provided IEEE paper)
life_years = 15
discount_rate = 0.04
CRF = (discount_rate * (1 + discount_rate)**life_years) / ((1 + discount_rate)**life_years - 1) # Capital Recovery Factor

C_E = 500.0 # Battery capacity cost [EUR/kWh]
C_P = 100.0 # Battery inverter/power cost [EUR/kW]
# eta_pv = 0.98       # PV MPPT efficiency
# eta_acdc = 0.95     # Grid rectifier efficiency
# eta_dcac = 0.95     # EV/Load inverter efficiency

# ===============
# 1.1 Degradation cost. Using THE POLYNOMIAL APPROACH
# ===============
c_rep = 100 # Replacement cost of the battery capacit [EUR/kWh]
# Coefficients of the degradation model from article of degradation costs
SoC_min = 0.2       # Minimum State of Charge
SoC_max = 0.9       # Maximum State of Char
DoD = SoC_max - SoC_min # Depth of Discharge
n_total = 5000

    
c_deg = c_rep/(n_total*DoD) # Linearized marginal degradation cost [EUR/kWh throughput]


# Technical Parameters
eta_pv = 0.99       # PV MPPT efficiency
eta_acdc = 0.99     # Grid rectifier efficiency
eta_dcac = 0.99     # EV/Load inverter efficiency
eta_c = 0.95        # Battery charging efficiency
eta_d = 0.95        # Battery discharging efficiency


c_rate = 0.5        # Max C-rate (e.g., 0.5C means a 10kWh battery can output max 5kW)

# ==========================================
# 2. OPTIMIZATION MODEL SETUP
# ==========================================

# Initialize the LP problem (Minimization)
model = pulp.LpProblem("Battery_Sizing_Optimization", pulp.LpMinimize)

# Decision Variables
E_B_max = pulp.LpVariable("E_B_max", lowBound=0, cat='Continuous') # Installed Capacity [kWh]
P_B_max = pulp.LpVariable("P_B_max", lowBound=0, cat='Continuous') # Installed Power [kW]

# Time-series Variables
E_B = pulp.LpVariable.dicts("E_B", time_steps, lowBound=0, cat='Continuous')
P_ch = pulp.LpVariable.dicts("P_ch", time_steps, lowBound=0, cat='Continuous')
P_dis = pulp.LpVariable.dicts("P_dis", time_steps, lowBound=0, cat='Continuous')
P_grid = pulp.LpVariable.dicts("P_grid", time_steps, lowBound=0, cat='Continuous')
P_curt = pulp.LpVariable.dicts("P_curt", time_steps, lowBound=0, cat='Continuous')

# ==========================================
# 3. OBJECTIVE FUNCTION
# ==========================================
# Minimize: Annualized CAPEX + OPEX (Grid costs + Linear Degradation costs)
# Note: Since T is exactly 1 year (2022), OPEX is already annual.
capex = CRF * (C_E * E_B_max + C_P * P_B_max)
opex_annual = pulp.lpSum([P_grid[t] * dt * tariff_profile[t] + c_deg * P_dis[t] * dt for t in time_steps])
model += capex + opex_annual

# ==========================================
# 4. CONSTRAINTS
# ==========================================

# Hardware limit: Rated power cannot exceed Capacity * C-rate
model += P_B_max <= c_rate * E_B_max, "C_rate_limit"

for t in time_steps:
    # 1. Power Balance
    model += (pv_profile[t] * eta_pv + P_grid[t] * eta_acdc + P_dis[t] == 
              (load_profile[t] / eta_dcac) + P_ch[t] + P_curt[t]), f"Power_Balance_{t}"
    
    # 1.5 Curtailment Limit (cannot curtail more than available PV)
    model += P_curt[t] <= pv_profile[t] * eta_pv, f"Curtailment_Limit_{t}"
    
    # 2. Energy Dynamics
    if t == 0:
        # Initial condition (assume battery starts at 50% capacity)
        model += E_B[t] == 0.5 * E_B_max + (P_ch[t] * eta_c - P_dis[t] * (1.0 / eta_d)) * dt, f"Energy_Dyn_Init_{t}"
    else:
        model += E_B[t] == E_B[t-1] + (P_ch[t] * eta_c - P_dis[t] * (1.0 / eta_d)) * dt, f"Energy_Dyn_{t}"
        
    # 3. State of Charge Bounds (Linearized using E_B_max)
    model += E_B[t] >= SoC_min * E_B_max, f"SoC_Min_{t}"
    model += E_B[t] <= SoC_max * E_B_max, f"SoC_Max_{t}"
    
    # 4. Power Bounds
    model += P_ch[t] <= P_B_max, f"P_ch_Max_{t}"
    model += P_dis[t] <= P_B_max, f"P_dis_Max_{t}"

# ==========================================
# 5. SOLVE & EXTRACT RESULTS
# ==========================================

print("Solving the sizing optimization...")
model.solve(pulp.PULP_CBC_CMD(msg=0)) # Using PuLP's default open-source CBC solver

if pulp.LpStatus[model.status] == 'Optimal':
    if mode == "caltech_ev":
        mode_str = "CALTECH EV CHARGERS ONLY"
    elif mode == "ev":
        mode_str = "EV CHARGERS ONLY"
    else:
        mode_str = "SUPERMARKET ONLY"
        
    e_b_opt = float(E_B_max.varValue)
    p_b_opt = float(P_B_max.varValue)
    ann_total_cost = float(pulp.value(model.objective))
    battery_capex = C_E * e_b_opt + C_P * p_b_opt
    ann_capex = CRF * battery_capex
    ann_opex_with_bat = ann_total_cost - ann_capex

    # Full-year PV-only baseline (no battery, zero grid re-injection)
    p_grid_no_bat = np.maximum(0.0, (load_profile / eta_dcac) - (pv_profile * eta_pv)) / eta_acdc
    ann_opex_no_bat = float(np.sum(p_grid_no_bat * dt * tariff_profile))
    ann_opex_saved = ann_opex_no_bat - ann_opex_with_bat
    payback_years = (battery_capex / ann_opex_saved) if ann_opex_saved > 1e-6 else None

    print(f"\n--- OPTIMAL HARDWARE SIZING [{mode_str}] ---")
    print(f"Battery Capacity (E_B_max): {e_b_opt:.2f} kWh")
    print(f"Battery Rated Power (P_B_max): {p_b_opt:.2f} kW")
    print(f"Battery Investment (CAPEX): €{battery_capex:,.2f}")
    print(f"Total Annualized Cost (CAPEX + OPEX): €{ann_total_cost:,.2f}")
    print(f"Annual OPEX Saved vs. No-Battery: €{ann_opex_saved:,.2f}/yr" + (f" (Simple Payback: {payback_years:.1f} yrs)" if payback_years else ""))
    
    # Save/update hardware sizing results JSON for MPC usage
    sizing_json_path = Path(__file__).parent / "battery_sizing_results.json"
    import json
    sizing_dict = {}
    if sizing_json_path.exists():
        try:
            with open(sizing_json_path, 'r', encoding='utf-8') as f:
                sizing_dict = json.load(f)
        except Exception:
            sizing_dict = {}
    sizing_dict[mode] = {
        "name": mode_str,
        "E_B_max": round(e_b_opt, 2),
        "P_B_max": round(p_b_opt, 2),
        "c_rate": float(c_rate),
        "lifetime_years": int(life_years),
        "battery_capex_eur": round(battery_capex, 2),
        "annualized_cost_eur": round(ann_total_cost, 2),
        "annual_opex_no_battery_eur": round(ann_opex_no_bat, 2),
        "annual_opex_saved_eur": round(ann_opex_saved, 2),
        "payback_years": round(payback_years, 1) if payback_years is not None else None,
        "status": str(pulp.LpStatus[model.status]),
        "updated_at": str(pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"))
    }
    with open(sizing_json_path, 'w', encoding='utf-8') as f:
        json.dump(sizing_dict, f, indent=2)
    print(f"Saved sizing output for MPC to {sizing_json_path.name}")
    
    # Extract timeseries results into a DataFrame for easy plotting later
    results = pd.DataFrame({
        'PV_Gen_kW': pv_profile,
        'Load_kW': load_profile,
        'Tariff_EUR_kWh': tariff_profile,
        'E_B_kWh': [E_B[t].varValue for t in time_steps],
        'P_ch_kW': [P_ch[t].varValue for t in time_steps],
        'P_dis_kW': [P_dis[t].varValue for t in time_steps],
        'P_grid_kW': [P_grid[t].varValue for t in time_steps],
        'P_curt_kW': [P_curt[t].varValue for t in time_steps]
    })
    
    print("\nFirst 5 hours of operation:")
    print(results.head())

    # --- Plotting ---
    print("\nGenerating plots for the first 3 days to verify optimal behavior...")
    
    # We plot a slice of the data (e.g., first 3 days = 96 steps * 3) so the chart isn't too crowded
    plot_steps = min(T, 96 * 3) 
    res_plot = results.iloc[:plot_steps].copy()
    
    # Create a time axis for plotting (Hours)
    t_axis = np.arange(plot_steps) / 4.0 
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    # Plot 1: Power Balance
    if mode == "caltech_ev":
        axes[0].plot(t_axis, res_plot['Load_kW'], label='Caltech EV Demand', color='indigo', linestyle='-', linewidth=2)
        axes[0].set_title('Power Balance: Caltech Campus EV Demand (Only), Solar PV, & Grid Import')
    elif mode == "ev":
        axes[0].plot(t_axis, res_plot['Load_kW'], label='EV Charging Demand', color='teal', linestyle='-', linewidth=2)
        axes[0].set_title('Power Balance: EV Charging Demand (Only), Solar PV, & Grid Import')
    else:
        axes[0].plot(t_axis, res_plot['Load_kW'], label='Supermarket Demand', color='red', linestyle='--', linewidth=2)
        axes[0].set_title('Power Balance: Supermarket Demand (Only), Solar PV, & Grid Import')
        
    axes[0].plot(t_axis, res_plot['PV_Gen_kW'], label='PV Generation', color='orange')
    axes[0].plot(t_axis, res_plot['P_grid_kW'], label='Grid Import', color='black')
    axes[0].set_ylabel('Power (kW)')
    axes[0].legend(loc='upper right')
    axes[0].grid(True)
    
    # Plot 2: Battery Dynamics
    axes[1].plot(t_axis, res_plot['P_ch_kW'], label='Charge (kW)', color='blue')
    axes[1].plot(t_axis, res_plot['P_dis_kW'], label='Discharge (kW)', color='green')
    axes[1].plot(t_axis, res_plot['E_B_kWh'], label='Stored Energy (kWh)', color='purple', linewidth=2)
    # Add a dashed line representing the optimal battery capacity found
    axes[1].axhline(y=E_B_max.varValue, color='purple', linestyle=':', label='Max Capacity Limit')
    axes[1].set_ylabel('Power / Energy')
    axes[1].set_title('Battery Operation & Energy State (SoC)')
    axes[1].legend(loc='upper right')
    axes[1].grid(True)
    
    # Plot 3: Tariff and Curtailment
    ax3 = axes[2]
    ax3.plot(t_axis, res_plot['Tariff_EUR_kWh'], label='Tariff (€/kWh)', color='grey')
    ax3.set_ylabel('Tariff (€/kWh)')
    ax3.set_xlabel('Time (Hours)')
    
    ax3_twin = ax3.twinx()
    ax3_twin.plot(t_axis, res_plot['P_curt_kW'], label='PV Curtailed (kW)', color='orange', alpha=0.5, linestyle='-.')
    ax3_twin.set_ylabel('Curtailment (kW)')
    
    ax3.set_title('Electricity Tariff & PV Curtailment')
    
    # Combine legend for ax3 and ax3_twin
    lines, labels = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_twin.get_legend_handles_labels()
    ax3_twin.legend(lines + lines2, labels + labels2, loc='upper right')
    
    plt.tight_layout()
    # Save the plot to a file in case the environment cannot display it
    if mode == "caltech_ev":
        plot_filename = "optimization_results_caltech.png"
    elif mode == "ev":
        plot_filename = "optimization_results_ev.png"
    else:
        plot_filename = "optimization_results.png"
    output_plot_path = Path(__file__).parent / plot_filename
    plt.savefig(output_plot_path)
    print(f"Optimization plots successfully saved to: {output_plot_path}")
    plt.close()
else:
    print("Solver could not find an optimal solution. Check constraints.")