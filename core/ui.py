"""Shared Streamlit widgets and Plotly styling for RSW Sensor Lab Studio."""
from __future__ import annotations

from dataclasses import asdict, fields

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .process import WeldSchedule
from .sensors import SensorDesign, rogowski, diaphragm

# ---------------------------------------------------------------- palette
TEAL = "#0f5e66"
AMBER = "#c8811a"
SLATE = "#5b6770"
CRIMSON = "#b23a48"
SKY = "#4f8fbf"
INK = "#1d2327"
GRID = "#e6e9eb"
SERIES = [TEAL, AMBER, CRIMSON, SLATE, SKY, "#7a5c99"]
DASH = ["solid", "dash", "dot", "dashdot", "longdash", "solid"]

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px;}
h1, h2, h3 {font-family: 'Georgia', 'Times New Roman', serif; color: #1d2327;}
.hero {background: linear-gradient(120deg, #0f5e66 0%, #134a52 60%, #1d2327 100%); color: #fff;
       padding: 1.4rem 1.6rem; border-radius: 10px; margin-bottom: 1rem;}
.hero h1 {color: #fff; margin: 0 0 .3rem 0; font-size: 2.0rem;}
.hero p {color: #d9eef0; margin: 0; font-size: 1.02rem;}
.card {border: 1px solid #dfe4e6; border-radius: 8px; padding: .8rem 1rem; background: #fbfcfc; height: 100%;}
.card h4 {margin: 0 0 .3rem 0; color: #0f5e66; font-family: Georgia, serif;}
.small {font-size: .86rem; color: #5b6770;}
.tag {display:inline-block; background:#e8f2f3; color:#0f5e66; border-radius: 4px; padding: 1px 7px;
      font-size: .78rem; margin-right: 4px;}
div[data-testid="stMetricValue"] {font-size: 1.35rem;}
</style>
"""


def style(fig, title="", x="", y="", height=360, legend=True):
    fig.update_layout(
        template="plotly_white", height=height, title=dict(text=title, x=0, font=dict(size=15, color=INK)),
        font=dict(family="Helvetica, Arial, sans-serif", size=12.5, color=INK),
        margin=dict(l=60, r=20, t=46 if title else 16, b=48), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0, bgcolor="rgba(0,0,0,0)"),
        paper_bgcolor="white", plot_bgcolor="white", hovermode="x unified")
    fig.update_xaxes(title_text=x, gridcolor=GRID, zeroline=False, linecolor="#c9d0d4", ticks="outside")
    fig.update_yaxes(title_text=y, gridcolor=GRID, zeroline=False, linecolor="#c9d0d4", ticks="outside")
    return fig


def setup_page(title):
    st.set_page_config(page_title=f"{title} · RSW Sensor Lab Studio", page_icon="⚡", layout="wide")


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- shared state
def _init_state():
    if "design" not in st.session_state:
        st.session_state["design"] = asdict(SensorDesign())
    if "sched" not in st.session_state:
        st.session_state["sched"] = asdict(WeldSchedule())


def get_design() -> SensorDesign:
    _init_state()
    return SensorDesign(**st.session_state["design"])


def get_sched() -> WeldSchedule:
    _init_state()
    return WeldSchedule(**st.session_state["sched"])


def _num(store, key, label, lo, hi, step, fmt=None, help=None, container=st, log=False):
    v = st.session_state[store][key]
    w = container.slider(label, min_value=float(lo), max_value=float(hi), value=float(v), step=float(step),
                         format=fmt, help=help, key=f"w_{store}_{key}")
    st.session_state[store][key] = w
    return w


PRESETS = {
    "Nominal weld": {},
    "Low current (undersized)": dict(current_kA=7.0),
    "High current (expulsion)": dict(current_kA=12.5),
    "Low force (expulsion)": dict(force_kN=1.9, current_kA=10.0),
    "Worn electrode, 7 mm face": dict(face_mm=7.0),
    "Worn electrode + stepper (+12 %)": dict(face_mm=7.0, current_kA=10.1),
    "Shunting through previous weld (25 %)": dict(shunt=0.25),
    "Oily / heavy-coated surface": dict(surface=2.0),
}


def apply_preset(name):
    base = asdict(WeldSchedule())
    base.update(PRESETS[name])
    st.session_state["sched"] = base
    for k in list(st.session_state):
        if k.startswith("w_sched_"):
            del st.session_state[k]


def preset_selector(container=st.sidebar):
    _init_state()
    qp = st.query_params.get("preset")
    names = list(PRESETS)
    if qp is not None and st.session_state.get("_qp_preset") != qp:
        st.session_state["_qp_preset"] = qp
        idx = int(qp) if str(qp).isdigit() else 0
        apply_preset(names[idx]); st.session_state["preset_name"] = names[idx]
    cur = st.session_state.get("preset_name", names[0])
    sel = container.selectbox("Scenario preset", names, index=names.index(cur), key="w_preset")
    if sel != cur:
        st.session_state["preset_name"] = sel
        apply_preset(sel)
        st.rerun()


def process_controls(container=st.sidebar, expanded=True):
    _init_state()
    with container.expander("Weld process", expanded=expanded):
        _num("sched", "current_kA", "Set current I [kA]", 5.0, 14.0, 0.1, "%.1f", "Mean secondary current (MFDC).")
        _num("sched", "weld_ms", "Weld time [ms]", 80.0, 400.0, 10.0, "%.0f")
        _num("sched", "force_kN", "Electrode force F [kN]", 1.5, 5.0, 0.05, "%.2f")
        _num("sched", "face_mm", "Electrode face diameter [mm]", 5.0, 8.5, 0.05, "%.2f",
             "Grows (mushrooms) with wear; 6.0 mm = freshly dressed.")
        _num("sched", "surface", "Surface condition (contact-R multiplier)", 0.5, 2.5, 0.05, "%.2f",
             "1 = reference coil lot; >1 = oil, scale or heavier coating.")
        _num("sched", "shunt", "Shunted fraction of current", 0.0, 0.5, 0.01, "%.2f",
             "Part of the gun current bypasses through a neighbouring weld.")
        _num("sched", "ripple_pp", "Current ripple (pp / mean)", 0.0, 0.2, 0.005, "%.3f")
        _num("sched", "wobble", "Regulator wobble (rms / mean)", 0.0, 0.05, 0.001, "%.3f")
    return get_sched()


def design_controls(container=st.sidebar, expanded=False, groups=("coil", "volt", "acq", "est", "force")):
    _init_state()
    if "coil" in groups:
        with container.expander("Rogowski coil (current)", expanded=expanded):
            _num("design", "coil_N", "Turns N", 50, 3000, 10, "%.0f")
            _num("design", "coil_r_in_mm", "Inner radius [mm]", 15.0, 80.0, 1.0, "%.0f")
            _num("design", "coil_r_out_mm", "Outer radius [mm]", 20.0, 100.0, 1.0, "%.0f")
            _num("design", "coil_h_mm", "Core height [mm]", 3.0, 30.0, 0.5, "%.1f")
            _num("design", "coil_r_term", "Termination resistance [Ohm]", 10.0, 10000.0, 10.0, "%.0f")
            _num("design", "coil_noise_mv", "Channel noise [mV rms]", 0.1, 20.0, 0.1, "%.1f")
            _num("design", "coil_offset_mv", "Amplifier offset [mV]", 0.0, 5.0, 0.05, "%.2f")
            _num("design", "integ_leak_s", "Integrator leak time constant [s] (0 = none)", 0.0, 50.0, 0.05, "%.2f")
            st.session_state["design"]["offset_null"] = st.checkbox("Null offset in pre-weld window",
                value=st.session_state["design"]["offset_null"], key="w_null")
            st.session_state["design"]["zero_end"] = st.checkbox("Zero again after the weld (two-point)",
                value=st.session_state["design"]["zero_end"], key="w_zero")
    if "volt" in groups:
        with container.expander("Voltage taps", expanded=expanded):
            _num("design", "tap_loop_cm2", "Enclosed loop area [cm²]", 0.0, 250.0, 1.0, "%.0f",
                 "Twisting the leads and routing them along the arm reduces this.")
            _num("design", "l_per_cm2_nh", "Coupling [nH per cm²]", 0.5, 5.0, 0.1, "%.1f")
            _num("design", "v_noise_mv", "Channel noise [mV rms]", 0.1, 30.0, 0.1, "%.1f")
            _num("design", "skew_us", "Skew vs current channel [µs]", 0.0, 60.0, 1.0, "%.0f")
    if "acq" in groups:
        with container.expander("Acquisition", expanded=expanded):
            _num("design", "fs_khz", "Sample rate [kHz]", 4.0, 100.0, 1.0, "%.0f")
            _num("design", "adc_bits", "ADC resolution [bit]", 8, 20, 1, "%.0f")
            _num("design", "v_range", "ADC range ± [V]", 0.5, 10.0, 0.1, "%.1f")
            _num("design", "aa_ratio", "Anti-alias cut-off / fs", 0.1, 0.49, 0.01, "%.2f")
    if "est" in groups:
        with container.expander("Resistance estimator", expanded=expanded):
            _num("design", "rls_lambda", "Single-RLS forgetting λ", 0.85, 0.9999, 0.0001, "%.4f")
            _num("design", "rls_lambda_L", "Two-scale inductance λ_L", 0.99, 0.99999, 0.00001, "%.5f")
            opts = ["two-scale", "RLS", "period mean", "point-wise"]
            st.session_state["design"]["estimator"] = st.selectbox("Estimator used by the monitor", opts,
                index=opts.index(st.session_state["design"]["estimator"]), key="w_est")
    if "force" in groups:
        with container.expander("Force channel (piezoresistive)", expanded=expanded):
            _num("design", "cyl_bore_mm", "Cylinder bore [mm]", 63.0, 200.0, 1.0, "%.0f")
            _num("design", "pr_a_um", "Diaphragm side a [µm]", 300.0, 3000.0, 10.0, "%.0f")
            _num("design", "pr_h_um", "Diaphragm thickness h [µm]", 10.0, 150.0, 1.0, "%.0f")
            _num("design", "pr_vs", "Bridge supply Vs [V]", 1.0, 12.0, 0.5, "%.1f")
            _num("design", "f_mech_hz", "Arm / cylinder coupling bandwidth [Hz]", 5.0, 1000.0, 5.0, "%.0f")
    return get_design()


def reset_buttons(container=st.sidebar):
    c1, c2 = container.columns(2)
    if c1.button("Reset process", use_container_width=True):
        st.session_state["sched"] = asdict(WeldSchedule())
        for k in list(st.session_state):
            if k.startswith("w_sched_"):
                del st.session_state[k]
        st.rerun()
    if c2.button("Reset design", use_container_width=True):
        st.session_state["design"] = asdict(SensorDesign())
        for k in list(st.session_state):
            if k.startswith("w_design_") or k in ("w_null", "w_zero", "w_est"):
                del st.session_state[k]
        st.rerun()


def kpi_row(items):
    cols = st.columns(len(items))
    for c, (label, value, helptext) in zip(cols, items):
        c.metric(label, value, help=helptext)


def sidebar_footer():
    st.sidebar.markdown("---")
    st.sidebar.caption("RSW Sensor Lab Studio · GUC Sensing Technology project · "
                       "Khalid Waleed · Mohamed Hany · Sherif Essam")
