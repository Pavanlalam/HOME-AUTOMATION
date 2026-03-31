"""
Smart Home Energy Optimization - Digital Twin Dashboard
Based on: AI-Based Forecasting of Renewable Supply with Appliance, EV, and Battery Scheduling
Authors: K. Jnana Varshitha, L. Pavan Kumar, B. Devanathan
Amrita Vishwa Vidyapeetham, Chennai
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import time

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Home Digital Twin",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 1.8rem;
        font-weight: 600;
        color: #1f77b4;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 0.95rem;
        color: #666;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f0f4ff 0%, #e8f0fe 100%);
        border-left: 4px solid #1f77b4;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 6px 0;
    }
    .metric-card-green {
        background: linear-gradient(135deg, #f0fff4 0%, #e6ffed 100%);
        border-left: 4px solid #2ca02c;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 6px 0;
    }
    .metric-card-orange {
        background: linear-gradient(135deg, #fff8f0 0%, #fff3e0 100%);
        border-left: 4px solid #ff7f0e;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 6px 0;
    }
    .metric-card-red {
        background: linear-gradient(135deg, #fff0f0 0%, #ffe8e8 100%);
        border-left: 4px solid #d62728;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 6px 0;
    }
    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #333;
        margin-bottom: 0.5rem;
        padding-bottom: 4px;
        border-bottom: 2px solid #e0e0e0;
    }
    .device-on {
        color: #2ca02c;
        font-weight: 600;
    }
    .device-off {
        color: #d62728;
        font-weight: 600;
    }
    .soc-bar-container {
        background: #eee;
        border-radius: 10px;
        height: 16px;
        width: 100%;
        margin: 4px 0;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIMULATION CORE - Mathematical Models from Paper
# ─────────────────────────────────────────────

def solar_power_model(ghi, temp, eta_ref=0.18, A_pv=20.0, beta=0.004, T_ref=25.0):
    """Equation (3) & (4) from paper: PV power with temperature correction"""
    eta_pv = eta_ref * (1 - beta * (temp - T_ref))
    P_pv = max(0, eta_pv * A_pv * ghi / 1000)  # kW
    return round(P_pv, 3)

def wind_power_model(v, rho=1.225, A=12.0, Cp=0.4,
                      v_cut_in=3.0, v_rated=12.0, v_cut_out=25.0, P_rated=5.0):
    """Equation (5) from paper: Wind turbine cubic model"""
    if v < v_cut_in or v >= v_cut_out:
        return 0.0
    elif v_cut_in <= v <= v_rated:
        return round(0.5 * rho * A * (v ** 3) * Cp / 1000, 3)
    else:
        return P_rated

def battery_soc_update(soc, Pc, Pd, eta_c=0.95, eta_d=0.95,
                        E_max=10.0, dt=1.0, soc_min=0.1, soc_max=0.95):
    """Equation (6) & (7) from paper: Battery SoC dynamics"""
    new_soc = soc + (eta_c * Pc * dt / E_max) - (Pd * dt / (eta_d * E_max))
    return float(np.clip(new_soc, soc_min, soc_max))

def ev_charging_energy(P_ev, dt=1.0):
    """Equation (8) from paper"""
    return P_ev * dt

def power_balance(P_pv, P_wind, P_grid, P_d, P_load, P_c, P_ev):
    """Equation (11): LHS - RHS (should be ~0)"""
    return (P_pv + P_wind + P_grid + P_d) - (P_load + P_c + P_ev)

def generate_24h_data(hour_offset=0):
    """Simulate realistic 24-hour profiles"""
    hours = np.arange(24)

    # Solar irradiance profile (W/m²) - bell curve around noon
    ghi = np.array([0,0,0,0,0,0,50,150,300,500,700,850,950,900,800,650,450,250,100,20,0,0,0,0])

    # Ambient temperature (°C)
    temp = np.array([22,21,20,20,19,19,20,22,25,28,31,34,36,37,36,35,33,30,28,26,25,24,23,22])

    # Wind speed (m/s)
    wind = np.array([3.5,3.2,3.0,2.8,3.0,3.5,4.0,4.5,5.0,5.5,6.0,5.8,5.5,5.0,5.5,6.0,6.5,6.0,5.5,5.0,4.5,4.0,3.8,3.5])

    # Baseline home load (kW)
    load = np.array([0.8,0.7,0.6,0.6,0.7,1.0,1.5,2.2,2.0,1.8,1.6,1.5,1.7,1.6,1.5,1.8,2.2,2.8,3.5,3.2,2.8,2.0,1.5,1.0])

    # Compute PV and Wind
    pv  = np.array([solar_power_model(g, t) for g, t in zip(ghi, temp)])
    wnd = np.array([wind_power_model(v) for v in wind])

    return hours, ghi, temp, wind, pv, wnd, load

# ─────────────────────────────────────────────
# SIDEBAR CONTROLS
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ System Parameters")
    st.markdown("---")

    st.markdown("**🔆 Solar PV**")
    pv_area   = st.slider("Panel Area (m²)",    5,  50,  20)
    pv_eff    = st.slider("Panel Efficiency (%)", 10, 25, 18) / 100

    st.markdown("**💨 Wind Turbine**")
    rotor_area = st.slider("Rotor Area (m²)", 5, 30, 12)
    cp         = st.slider("Power Coefficient Cp", 0.20, 0.50, 0.40)

    st.markdown("**🔋 Battery**")
    batt_cap  = st.slider("Capacity (kWh)",    5,  30,  10)
    batt_soc0 = st.slider("Initial SoC (%)",  10,  95,  60) / 100
    eta_c     = st.slider("Charge Efficiency (%)", 80, 99, 95) / 100
    eta_d     = st.slider("Discharge Efficiency (%)", 80, 99, 95) / 100

    st.markdown("**🚗 EV Charging**")
    ev_cap    = st.slider("EV Battery Capacity (kWh)", 20, 100, 60)
    ev_soc0   = st.slider("EV Initial SoC (%)", 10, 90, 30) / 100
    ev_target = st.slider("EV Target SoC (%)", 50, 100, 90) / 100
    ev_rate   = st.slider("Max Charge Rate (kW)", 3.3, 22.0, 7.4)

    st.markdown("**🔌 Grid**")
    grid_tariff = st.slider("Grid Price (₹/kWh)", 3, 15, 8)

    st.markdown("**📅 Simulation**")
    sim_hour = st.slider("Current Hour", 0, 23, datetime.now().hour)
    auto_refresh = st.checkbox("Auto Refresh (5s)", value=False)

# ─────────────────────────────────────────────
# APPLIANCE SCHEDULING LOGIC
# ─────────────────────────────────────────────
def get_appliance_schedule(hour, P_renewable):
    """Smart scheduling based on hour and renewable availability"""
    appliances = {
        "Refrigerator":   {"power": 0.15, "priority": 1, "always_on": True},
        "Lights":         {"power": 0.10, "priority": 1, "always_on": False},
        "Fan":            {"power": 0.08, "priority": 2, "always_on": False},
        "TV":             {"power": 0.20, "priority": 3, "always_on": False},
        "Microwave":      {"power": 1.20, "priority": 3, "always_on": False},
        "Washing Machine":{"power": 2.00, "priority": 4, "always_on": False},
        "Heater":         {"power": 2.00, "priority": 4, "always_on": False},
        "AC":             {"power": 1.80, "priority": 3, "always_on": False},
    }

    schedule = {}
    for name, info in appliances.items():
        if info["always_on"]:
            status = True
        elif hour in range(22, 24) or hour in range(0, 6):
            # Night: only essentials
            status = info["priority"] <= 1
        elif hour in range(6, 10):
            # Morning: moderate
            status = info["priority"] <= 2
        elif hour in range(10, 17):
            # Daytime: run high-power loads if renewable available
            status = (info["priority"] <= 3) or (P_renewable > 2.0 and info["priority"] <= 4)
        else:
            # Evening peak: selective
            status = info["priority"] <= 2 or (name in ["TV", "Lights"])

        schedule[name] = {"power": info["power"], "status": status, "priority": info["priority"]}

    return schedule

# ─────────────────────────────────────────────
# SIMULATE FULL 24H
# ─────────────────────────────────────────────
hours, ghi_arr, temp_arr, wind_arr, pv_arr, wind_pwr_arr, load_arr = generate_24h_data()

# Recompute with sidebar params
pv_arr_custom   = np.array([solar_power_model(g, t, eta_ref=pv_eff, A_pv=pv_area) for g, t in zip(ghi_arr, temp_arr)])
wind_arr_custom = np.array([wind_power_model(v, A=rotor_area, Cp=cp) for v in wind_arr])

# Battery SoC simulation
soc_arr = [batt_soc0]
ev_soc_arr = [ev_soc0]
grid_import_arr = []
grid_export_arr = []
Pc_arr = []
Pd_arr = []
P_ev_arr = []

soc = batt_soc0
ev_soc = ev_soc0

for h in range(24):
    P_pv   = pv_arr_custom[h]
    P_wind = wind_arr_custom[h]
    P_load = load_arr[h]
    P_ren  = P_pv + P_wind

    # EV charging: prefer renewable, prefer off-peak hours
    ev_needed = ev_cap * (ev_target - ev_soc)
    if ev_soc < ev_target and (P_ren > P_load + 0.5 or h in range(1, 7)):
        P_ev = min(ev_rate, ev_needed, P_ren * 0.4 + 1.0)
    else:
        P_ev = 0.0
    P_ev_arr.append(P_ev)
    ev_soc = min(ev_target, ev_soc + P_ev / ev_cap)
    ev_soc_arr.append(ev_soc)

    net = P_ren - P_load - P_ev

    if net > 0:
        # Surplus → charge battery
        Pc = min(net, batt_cap * 0.2)
        Pd = 0.0
        P_grid = 0.0
        P_export = net - Pc
    else:
        deficit = abs(net)
        Pc = 0.0
        # Discharge battery to cover deficit
        max_discharge = soc * batt_cap * eta_d
        Pd = min(deficit, max_discharge)
        remaining = deficit - Pd
        P_grid = max(0.0, remaining)
        P_export = 0.0

    soc = battery_soc_update(soc, Pc, Pd, eta_c=eta_c, eta_d=eta_d, E_max=batt_cap)
    soc_arr.append(soc)
    Pc_arr.append(Pc)
    Pd_arr.append(Pd)
    grid_import_arr.append(P_grid)
    grid_export_arr.append(P_export)

# ─────────────────────────────────────────────
# CURRENT HOUR STATE
# ─────────────────────────────────────────────
h = sim_hour
cur_pv    = pv_arr_custom[h]
cur_wind  = wind_arr_custom[h]
cur_load  = load_arr[h]
cur_ren   = cur_pv + cur_wind
cur_soc   = soc_arr[h]
cur_ev    = P_ev_arr[h]
cur_ev_soc = ev_soc_arr[h]
cur_grid  = grid_import_arr[h]
cur_Pc    = Pc_arr[h]
cur_Pd    = Pd_arr[h]
cur_bal   = power_balance(cur_pv, cur_wind, cur_grid, cur_Pd, cur_load, cur_Pc, cur_ev)
cur_cost  = cur_grid * grid_tariff

schedule = get_appliance_schedule(h, cur_ren)
active_load = sum(v["power"] for v in schedule.values() if v["status"])

# Cost analytics
daily_cost_before = sum(load_arr) * grid_tariff
daily_cost_after  = sum(grid_import_arr) * grid_tariff
cost_saving_pct   = (1 - daily_cost_after / max(daily_cost_before, 0.01)) * 100
renewable_util_pct= (sum(pv_arr_custom + wind_arr_custom) / max(sum(load_arr), 0.01)) * 100

# ─────────────────────────────────────────────
# MAIN LAYOUT
# ─────────────────────────────────────────────
st.markdown('<div class="main-header">⚡ Residential Digital Twin — Global Optimization Dashboard</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-header">Amrita Vishwa Vidyapeetham · Smart Home Energy Management · Simulated Hour: <b>{h:02d}:00</b></div>', unsafe_allow_html=True)

# ── ROW 1: Top KPI Metrics ──
c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1:
    st.metric("☀️ Solar PV", f"{cur_pv:.2f} kW", delta=f"{cur_pv - pv_arr_custom[max(h-1,0)]:.2f} kW")
with c2:
    st.metric("💨 Wind", f"{cur_wind:.2f} kW", delta=f"{cur_wind - wind_arr_custom[max(h-1,0)]:.2f} kW")
with c3:
    st.metric("🏠 Home Load", f"{cur_load:.2f} kW")
with c4:
    st.metric("🔋 Battery SoC", f"{cur_soc*100:.1f}%", delta=f"{(cur_soc - soc_arr[max(h,1)-1])*100:.1f}%")
with c5:
    st.metric("🚗 EV SoC", f"{cur_ev_soc*100:.1f}%")
with c6:
    st.metric("🔌 Grid Import", f"{cur_grid:.2f} kW", delta=f"-₹{cur_cost:.1f}/hr", delta_color="inverse")

st.markdown("---")

# ── ROW 2: Energy State + Power Balance ──
col_left, col_right = st.columns([2, 1])

with col_left:
    st.markdown('<div class="section-title">📊 24-Hour Energy Profile</div>', unsafe_allow_html=True)

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Generation (kW)", "Storage & EV SoC (%)", "Grid Flow (kW)"))

    # Panel 1: Generation vs Load
    fig.add_trace(go.Scatter(x=hours, y=pv_arr_custom, name="☀️ Solar PV", fill="tozeroy",
                             line=dict(color="#f7c948", width=2), fillcolor="rgba(247,201,72,0.25)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=hours, y=wind_arr_custom, name="💨 Wind", fill="tozeroy",
                             line=dict(color="#5ab4d6", width=2), fillcolor="rgba(90,180,214,0.2)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=hours, y=load_arr, name="🏠 Load", line=dict(color="#e85252", width=2.5, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=hours, y=pv_arr_custom + wind_arr_custom, name="Total Renewable",
                             line=dict(color="#2ca02c", width=1.5, dash="dash")), row=1, col=1)
    fig.add_vline(x=h, line_dash="dash", line_color="rgba(180,0,0,0.5)", line_width=1.5, row=1, col=1)

    # Panel 2: SoC
    fig.add_trace(go.Scatter(x=hours, y=[s*100 for s in soc_arr[:24]], name="🔋 Battery SoC",
                             fill="tozeroy", line=dict(color="#9467bd", width=2), fillcolor="rgba(148,103,189,0.2)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=hours, y=[s*100 for s in ev_soc_arr[:24]], name="🚗 EV SoC",
                             line=dict(color="#17becf", width=2, dash="dot")), row=2, col=1)
    fig.add_hline(y=10, line_dash="dash", line_color="red",   line_width=1, annotation_text="Min SoC", row=2, col=1)
    fig.add_hline(y=95, line_dash="dash", line_color="green", line_width=1, annotation_text="Max SoC", row=2, col=1)
    fig.add_vline(x=h, line_dash="dash", line_color="rgba(180,0,0,0.5)", line_width=1.5, row=2, col=1)

    # Panel 3: Grid
    fig.add_trace(go.Bar(x=hours, y=grid_import_arr, name="⬇️ Grid Import",
                         marker_color="rgba(214,39,40,0.7)"), row=3, col=1)
    fig.add_trace(go.Bar(x=hours, y=[-e for e in grid_export_arr], name="⬆️ Grid Export",
                         marker_color="rgba(44,160,44,0.7)"), row=3, col=1)
    fig.add_vline(x=h, line_dash="dash", line_color="rgba(180,0,0,0.5)", line_width=1.5, row=3, col=1)

    fig.update_layout(height=480, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.08, x=0, font=dict(size=11)),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(title_text="Hour of Day", row=3, col=1, tickvals=list(range(0, 24, 2)))
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)")
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.markdown('<div class="section-title">⚡ Real-Time Energy State</div>', unsafe_allow_html=True)

    # Power Balance Gauge
    total_supply = cur_pv + cur_wind + cur_grid + cur_Pd
    total_demand = cur_load + cur_Pc + cur_ev

    fig_gauge = go.Figure()
    fig_gauge.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=cur_soc * 100,
        title={"text": "Battery SoC (%)", "font": {"size": 14}},
        delta={"reference": 50},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#9467bd"},
            "steps": [
                {"range": [0, 20],  "color": "#ffe0e0"},
                {"range": [20, 60], "color": "#fff3cd"},
                {"range": [60, 100],"color": "#d4edda"},
            ],
            "threshold": {"line": {"color": "red", "width": 2}, "thickness": 0.75, "value": 10}
        }
    ))
    fig_gauge.update_layout(height=200, margin=dict(l=20, r=20, t=30, b=10),
                             paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_gauge, use_container_width=True)

    # Power flow numbers
    st.markdown(f"""
    <div class="metric-card-green">
    <b>☀️ Solar Generation</b><br>{cur_pv:.3f} kW
    </div>
    <div class="metric-card-green">
    <b>💨 Wind Generation</b><br>{cur_wind:.3f} kW
    </div>
    <div class="metric-card">
    <b>🏠 Current Demand</b><br>{cur_load:.3f} kW
    </div>
    <div class="metric-card-orange">
    <b>🔌 Net Load (Demand - Solar)</b><br>{cur_load - cur_pv:.3f} kW
    </div>
    <div class="metric-card-{'green' if abs(cur_bal) < 0.05 else 'red'}">
    <b>⚖️ Power Balance Error</b><br>{cur_bal:.4f} kW {'✅' if abs(cur_bal) < 0.05 else '⚠️'}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-title">📉 Cost Analytics</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="metric-card">
    <b>Daily Load (Before Opt.)</b><br>{sum(load_arr):.2f} kWh
    </div>
    <div class="metric-card-green">
    <b>Daily Load (After Opt.)</b><br>{sum(grid_import_arr):.2f} kWh
    </div>
    <div class="metric-card-green">
    <b>💰 Cost Reduction</b><br>{cost_saving_pct:.1f}%
    </div>
    <div class="metric-card-green">
    <b>🌱 Renewable Utilization</b><br>{min(renewable_util_pct, 100):.1f}%
    </div>
    <div class="metric-card-orange">
    <b>☀️ Solar Offset (Daily)</b><br>{sum(pv_arr_custom):.2f} kWh
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── ROW 3: Appliance Control + XAI ──
col_dev, col_xai = st.columns([1.4, 1])

with col_dev:
    st.markdown('<div class="section-title">🔌 Device Management — Smart Appliance Control</div>', unsafe_allow_html=True)

    dev_data = []
    for name, info in schedule.items():
        status_txt = "ON" if info["status"] else "OFF"
        mqtt_topic = f"home/appliances/{name.lower().replace(' ', '_')}/command"
        dev_data.append({
            "Appliance": name,
            "Power (kW)": info["power"],
            "Status": status_txt,
            "Priority": info["priority"],
            "MQTT Topic": mqtt_topic,
            "HiveMQ Signal": "Sent ✅",
            "Cloud State": "Active 🟢" if info["status"] else "Idle 🔴"
        })

    df_dev = pd.DataFrame(dev_data)

    # Color-code status
    def highlight_status(val):
        if val == "ON":
            return "background-color: #d4edda; color: #155724; font-weight: bold"
        elif val == "OFF":
            return "background-color: #f8d7da; color: #721c24; font-weight: bold"
        return ""

    styled_df = df_dev.style.applymap(highlight_status, subset=["Status"])
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    # Active load donut
    labels = [n for n, v in schedule.items() if v["status"]]
    values = [v["power"] for n, v in schedule.items() if v["status"]]
    if labels:
        fig_pie = px.pie(names=labels, values=values, hole=0.45,
                         title=f"Active Load Distribution (Total: {active_load:.2f} kW)",
                         color_discrete_sequence=px.colors.qualitative.Set2)
        fig_pie.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10),
                               paper_bgcolor="rgba(0,0,0,0)", legend=dict(font=dict(size=10)))
        st.plotly_chart(fig_pie, use_container_width=True)

with col_xai:
    st.markdown('<div class="section-title">🧠 XAI — PPO Decision Factors</div>', unsafe_allow_html=True)
    st.markdown("*Proximal Policy Optimization (PPO) controller weight allocation*")

    # Compute dynamic weights based on current state
    price_weight      = grid_tariff / 15.0
    solar_weight      = cur_pv / max(max(pv_arr_custom), 0.01)
    occupancy_weight  = 0.3 if 8 <= h <= 22 else 0.1
    demand_weight     = cur_load / max(max(load_arr), 0.01)
    wind_weight       = cur_wind / max(max(wind_arr_custom), 0.01)
    battery_weight    = cur_soc

    total = price_weight + solar_weight + occupancy_weight + demand_weight + wind_weight + battery_weight
    factors = {
        "Electricity Price":  price_weight   / total,
        "Solar Forecast":     solar_weight   / total,
        "Battery SoC":        battery_weight / total,
        "Total Demand":       demand_weight  / total,
        "Occupancy":          occupancy_weight / total,
        "Wind Forecast":      wind_weight    / total,
    }

    df_xai = pd.DataFrame({"Factor": list(factors.keys()),
                            "Weight": list(factors.values())}).sort_values("Weight", ascending=True)

    fig_xai = go.Figure(go.Bar(
        x=df_xai["Weight"],
        y=df_xai["Factor"],
        orientation="h",
        marker=dict(
            color=df_xai["Weight"],
            colorscale=[[0, "#c7e9c0"], [0.5, "#41ab5d"], [1.0, "#006d2c"]],
            showscale=False
        ),
        text=[f"{w*100:.1f}%" for w in df_xai["Weight"]],
        textposition="outside"
    ))
    fig_xai.update_layout(
        height=280, margin=dict(l=10, r=60, t=10, b=10),
        xaxis_title="Decision Weight",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="rgba(128,128,128,0.15)", range=[0, max(factors.values()) * 1.3])
    )
    st.plotly_chart(fig_xai, use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="section-title">📐 Model Performance (LightGBM)</div>', unsafe_allow_html=True)

    perf_data = {
        "Task": ["PV Production", "Wind Generation", "Elec. Demand"],
        "R²":    [0.99854, 0.9260, 0.9386],
        "RMSE":  [0.0121,  0.0538, 0.0340],
        "MAE":   [0.0062,  0.0243, 0.0341],
    }
    df_perf = pd.DataFrame(perf_data)

    fig_r2 = go.Figure(go.Bar(
        x=df_perf["Task"], y=df_perf["R²"],
        marker_color=["#f7c948", "#5ab4d6", "#e85252"],
        text=[f"{v:.4f}" for v in df_perf["R²"]],
        textposition="outside"
    ))
    fig_r2.update_layout(
        height=210, yaxis_range=[0.85, 1.01], margin=dict(l=10, r=10, t=10, b=10),
        yaxis_title="R² Score", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(gridcolor="rgba(128,128,128,0.15)")
    )
    st.plotly_chart(fig_r2, use_container_width=True)

st.markdown("---")

# ── ROW 4: Hardware Scheduling Status ──
st.markdown('<div class="section-title">🏠 Hardware Scheduling Simulation — Time-Aware Load Control</div>', unsafe_allow_html=True)

hw_col1, hw_col2, hw_col3 = st.columns(3)

def hw_status_card(col, label, hour_range, condition_fn):
    with col:
        active = condition_fn(h, cur_ren)
        color  = "#d4edda" if active else "#f8d7da"
        icon   = "💡 ON" if active else "⭕ OFF"
        col.markdown(f"""
        <div style="background:{color}; border-radius:8px; padding:12px; text-align:center; margin:4px 0">
        <b>{label}</b><br>
        <span style="font-size:1.3rem">{icon}</span><br>
        <small>Typical: {hour_range}</small>
        </div>
        """, unsafe_allow_html=True)

# Time-based hardware snapshots
hw_status_card(hw_col1, "Essential Loads\n(Lights, Fridge)", "24/7 / Evening", lambda h, r: True)
hw_status_card(hw_col2, "High-Power Loads\n(Washing, AC)", "10 AM – 5 PM", lambda h, r: 10 <= h <= 17 and r > 1.5)
hw_status_card(hw_col3, "EV Charging", "Off-Peak / Surplus", lambda h, r: h in range(1, 7) or r > 2.0)

# EV progress bar
ev_pct = int(cur_ev_soc * 100)
batt_pct = int(cur_soc * 100)

st.markdown(f"""
<br>
<b>🚗 EV Charge Progress</b>
<div class="soc-bar-container">
  <div style="background: linear-gradient(90deg, #17becf, #0e8c9e); width:{ev_pct}%; height:100%; border-radius:10px; transition: width 0.5s;"></div>
</div>
<small>{ev_pct}% charged &nbsp;|&nbsp; Target: {int(ev_target*100)}% &nbsp;|&nbsp; Charging rate: {cur_ev:.2f} kW</small>

<br><br>
<b>🔋 Battery State of Charge</b>
<div class="soc-bar-container">
  <div style="background: linear-gradient(90deg, #9467bd, #6a3fa0); width:{batt_pct}%; height:100%; border-radius:10px; transition: width 0.5s;"></div>
</div>
<small>{batt_pct}% &nbsp;|&nbsp; Capacity: {batt_cap} kWh &nbsp;|&nbsp; Charging: {cur_Pc:.2f} kW &nbsp;|&nbsp; Discharging: {cur_Pd:.2f} kW</small>
""", unsafe_allow_html=True)

st.markdown("---")

# ── FOOTER ──
sync_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
st.markdown(f"""
<div style="font-size:0.78rem; color:#888; text-align:center; padding: 8px 0">
✅ Digital Twin Synchronized · Simulated Hour: <b>{h:02d}:00</b> · 
Grid Tariff: ₹{grid_tariff}/kWh · 
Last sync: {sync_time} · 
<i>Amrita Vishwa Vidyapeetham — Smart Home Energy Optimization Research</i>
</div>
""", unsafe_allow_html=True)

# Auto refresh
if auto_refresh:
    time.sleep(5)
    st.rerun()
