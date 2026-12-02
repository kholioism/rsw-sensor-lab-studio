import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dataclasses import asdict

from core import ui
from core.sweeps import SWEEPS, run_sweep
from core.sensors import SensorDesign
from core.process import WeldSchedule

ui.inject_css()
st.title("Parameter Sweeps")
st.caption("Vary one design variable over a range. All other parameters stay at the values in the sidebar. "
           "Every point uses the same simulated welds and noise (common random numbers), so the curves show the "
           "effect of the parameter, not weld-to-weld scatter.")
sched = ui.process_controls(expanded=False)
design = ui.design_controls(expanded=False)
ui.reset_buttons()
ui.sidebar_footer()

keys = list(SWEEPS)
_qp = st.query_params.get("sweep")
if _qp in SWEEPS and st.session_state.get("_qp_sweep") != _qp:
    st.session_state["_qp_sweep"] = _qp; st.session_state["sweep_key"] = _qp
key = st.selectbox("Sweep", keys, format_func=lambda k: SWEEPS[k].title, index=keys.index(st.session_state.get("sweep_key", "loop")))
st.session_state["sweep_key"] = key
sw = SWEEPS[key]
st.markdown(f"<span class='tag'>question</span> {sw.question}", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
lo = c1.number_input(f"From [{sw.unit}]", value=float(sw.lo), format="%.5g", key=f"lo_{key}")
hi = c2.number_input(f"To [{sw.unit}]", value=float(sw.hi), format="%.5g", key=f"hi_{key}")
n = c3.slider("Points", 4, 25, 9, key=f"n_{key}")
reps = c4.slider("Welds per point", 1, 12, 6, key=f"reps_{key}")


@st.cache_data(show_spinner=False)
def do(key, lo, hi, n, reps, dd, sd):
    return run_sweep(key, lo, hi, n, SensorDesign(**dd), WeldSchedule(**sd), reps=reps)


with st.spinner("Simulating..."):
    df = do(key, lo, hi, n, reps, asdict(design), asdict(sched))

metrics = list(dict.fromkeys(df["metric"]))
cols = st.columns(2)
for j, m in enumerate(metrics):
    sub = df[df["metric"] == m]
    fig = go.Figure()
    for k, (s, g) in enumerate(sub.groupby("series", sort=False)):
        is_ref = any(w in s for w in ("limit", "guideline", "true"))
        fig.add_trace(go.Scatter(x=g["value"], y=g["y"], name=s, mode="lines" if is_ref else "lines+markers",
                                 line=dict(color=ui.CRIMSON if is_ref else ui.SERIES[k % len(ui.SERIES)],
                                           dash="dash" if is_ref else ui.DASH[k % len(ui.DASH)], width=1.5 if is_ref else 2.2)))
    ui.style(fig, m, f"{sw.var_label} [{sw.unit}]", m, height=380)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0), margin=dict(b=90))
    if sw.log:
        fig.update_xaxes(type="log")
    cols[j % 2].plotly_chart(fig, use_container_width=True)

with st.expander("Sweep table"):
    st.dataframe(df.pivot_table(index="value", columns=["metric", "series"], values="y"), use_container_width=True)
st.download_button("Download sweep (CSV)", df.to_csv(index=False), f"sweep_{key}.csv", "text/csv")
