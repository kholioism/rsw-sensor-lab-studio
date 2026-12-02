import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dataclasses import asdict

from core import ui
from core.process import simulate_process, label_welds, min_nugget, LABELS
from core.sensors import SensorDesign, acquire, block_mean
from core.sweeps import r_errors, current_error
from core.features import extract, FEATURES, FEATURE_INFO

ui.inject_css()
st.title("Weld Simulator")
st.caption("One weld through the process model and the full sensor chain. Change the process or the sensor "
           "design in the sidebar; every plot updates.")

ui.preset_selector()
sched = ui.process_controls(expanded=True)
design = ui.design_controls(expanded=False)
ui.reset_buttons()
seed = st.sidebar.number_input("Random seed (noise & wobble)", 0, 9999, 1, key="w_seed_sim")
ui.sidebar_footer()


@st.cache_data(show_spinner=False)
def run(sd, dd, seed):
    from core.process import WeldSchedule
    s = WeldSchedule(**sd); d = SensorDesign(**dd)
    b = s.to_batch(1); b["seed"] = np.array([float(seed)])
    pr = simulate_process(b)
    acq = acquire(b, pr, d, np.random.default_rng(seed))
    feats = extract(acq, b, {"two-scale": "R_comp", "RLS": "R_rls", "period mean": "R_avg", "point-wise": "R_pt"}[d.estimator])
    err = r_errors(acq, b)
    ierr = current_error(acq)
    lab = int(label_welds(pr, b["sheet_mm"])[0])
    return pr, acq, feats, err, ierr, lab


pr, acq, feats, err, ierr, lab = run(asdict(sched), asdict(design), seed)

t = acq["t"] * 1e3
dn = pr.nugget_mm[0]
ui.kpi_row([
    ("Nugget diameter", f"{dn:.2f} mm", f"Acceptance: ≥ 4√t = {min_nugget(sched.sheet_mm):.1f} mm"),
    ("Weld class (truth)", LABELS[lab], "From the process model: nugget size and expulsion."),
    ("Melting starts", f"{pr.t_melt[0]*1e3 - sched.pre_ms:.0f} ms" if np.isfinite(pr.t_melt[0]) else "never", "After current start"),
    ("Expulsion", f"at {pr.t_expulsion[0]*1e3 - sched.pre_ms:.0f} ms" if pr.expelled[0] else "none", ""),
    ("R error (two-scale)", f"{err['two-scale (ours)'][0]:.2f} µΩ", "RMS of 1-ms means vs true R"),
    ("RMS-current error", f"{ierr[1][0]:+.2f} %", "Rogowski + integrator vs true"),
])

tab1, tab2, tab3, tab4 = st.tabs(["Dynamic resistance", "Raw channels", "Force & nugget", "Features"])

with tab1:
    fs = acq["fs"]
    tb = np.arange(block_mean(acq["R_true"], fs).shape[1]) + 0.5
    Rt = block_mean(np.where(acq["gate"], acq["R_true"], np.nan), fs)[0] * 1e6
    fig = go.Figure()
    show_pt = st.checkbox("Show point-wise v/i at full rate (before averaging)", value=False)
    if show_pt:
        fig.add_trace(go.Scattergl(x=t, y=acq["R_pt"][0] * 1e6, name="point-wise v/i (raw)",
                                   line=dict(color="#c9d0d4", width=1)))
    styles = [("period mean", "R_avg", ui.SLATE, "dot"), ("single RLS", "R_rls", ui.AMBER, "dash"),
              ("two-scale (ours)", "R_comp", ui.TEAL, "solid")]
    for name, col, colr, dash in styles:
        fig.add_trace(go.Scatter(x=tb, y=block_mean(acq[col], fs)[0] * 1e6, name=f"{name}  ({err[name][0]:.2f} µΩ)",
                                 line=dict(color=colr, dash=dash, width=2.2 if col == "R_comp" else 1.6)))
    fig.add_trace(go.Scatter(x=tb, y=Rt, name="true R", line=dict(color=ui.CRIMSON, width=1.4, dash="longdash")))
    if pr.expelled[0]:
        fig.add_vline(x=pr.t_expulsion[0] * 1e3, line=dict(color=ui.CRIMSON, dash="dot"), annotation_text="expulsion")
    if np.isfinite(feats[0][FEATURES.index("t_beta_ms")]):
        fig.add_vline(x=feats[0][FEATURES.index("t_beta_ms")] + sched.pre_ms, line=dict(color=ui.SLATE, dash="dot"),
                      annotation_text="β-peak", annotation_position="bottom right")
    ui.style(fig, "Dynamic resistance R(t): true vs estimated (1 ms means; legend shows RMS error)",
             "time [ms]", "R [µΩ]", height=430)
    st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=t, y=acq["L_slow"][0] * 1e9, name="two-scale L estimate", line=dict(color=ui.TEAL)))
        fig.add_hline(y=acq["L_eff"][0] * 1e9, line=dict(color=ui.CRIMSON, dash="dash"), annotation_text="true L_eff")
        ui.style(fig, "Tap-loop inductance estimate", "time [ms]", "L [nH]", height=300)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = go.Figure()
        v = acq["v"][0]; ind = acq["L_eff"][0] * acq["didt_true"][0]
        fig.add_trace(go.Scattergl(x=t, y=v * 1e3, name="measured v", line=dict(color=ui.SLATE, width=1)))
        fig.add_trace(go.Scattergl(x=t, y=ind * 1e3, name="inductive part L·di/dt", line=dict(color=ui.AMBER, width=1)))
        ui.style(fig, "Electrode voltage and its inductive part", "time [ms]", "v [mV]", height=300)
        fig.update_xaxes(range=[sched.pre_ms + 40, sched.pre_ms + 52])
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Zoomed to 12 ms so the 2 kHz ripple is visible.")

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=t, y=acq["i_true"][0] / 1e3, name="true i", line=dict(color=ui.CRIMSON, width=1)))
        fig.add_trace(go.Scattergl(x=t, y=acq["i_hat"][0] / 1e3, name="Rogowski + integrator", line=dict(color=ui.TEAL, width=1, dash="dash")))
        ui.style(fig, "Secondary current", "time [ms]", "i [kA]", height=320)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=t, y=acq["e"][0], name="coil output at ADC", line=dict(color=ui.SLATE, width=1)))
        fig.add_hline(y=design.v_range, line=dict(color=ui.CRIMSON, dash="dot"), annotation_text="ADC limit")
        fig.add_hline(y=-design.v_range, line=dict(color=ui.CRIMSON, dash="dot"))
        ui.style(fig, "Rogowski coil output (∝ di/dt)", "time [ms]", "e [V]", height=320)
        st.plotly_chart(fig, use_container_width=True)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=t, y=(acq["i_hat"][0] - acq["i_true"][0]), name="current error", line=dict(color=ui.TEAL, width=1)))
    ui.style(fig, "Current measurement error (filter delay + integrated noise)", "time [ms]", "error [A]", height=260)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pr.t * 1e3, y=pr.F[0], name="electrode force (true)", line=dict(color=ui.CRIMSON, width=1.3)))
        fig.add_trace(go.Scattergl(x=t, y=acq["F_meas"][0], name="from cylinder pressure", line=dict(color=ui.TEAL, width=1.6)))
        ui.style(fig, "Electrode force", "time [ms]", "F [kN]", height=330)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pr.t * 1e3, y=pr.dn[0], name="nugget diameter", line=dict(color=ui.TEAL, width=2)))
        fig.add_trace(go.Scatter(x=pr.t * 1e3, y=pr.dc[0], name="contact diameter", line=dict(color=ui.SLATE, dash="dash")))
        fig.add_hline(y=min_nugget(sched.sheet_mm), line=dict(color=ui.CRIMSON, dash="dot"), annotation_text="4√t")
        ui.style(fig, "Nugget growth (process model)", "time [ms]", "diameter [mm]", height=330)
        st.plotly_chart(fig, use_container_width=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pr.t * 1e3, y=pr.theta[0], name="normalised temperature θ", line=dict(color=ui.AMBER)))
    ui.style(fig, "Normalised temperature of the weld zone (1 = melting)", "time [ms]", "θ [-]", height=250)
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    df = pd.DataFrame(dict(feature=FEATURES, value=np.round(feats[0], 3), meaning=[FEATURE_INFO[f] for f in FEATURES]))
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Download signals (CSV)", pd.DataFrame(dict(
        t_ms=t, i_true_A=acq["i_true"][0], i_meas_A=acq["i_hat"][0], v_V=acq["v"][0], coil_V=acq["e"][0],
        R_true_uOhm=acq["R_true"][0] * 1e6, R_twoscale_uOhm=acq["R_comp"][0] * 1e6, F_meas_kN=acq["F_meas"][0])).to_csv(index=False),
        "weld_signals.csv", "text/csv")
