import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from dataclasses import asdict

from core import ui
from core.monitor import Campaign, run_campaign, evaluate
from core.sensors import SensorDesign
from core.process import LABELS

ui.inject_css()
st.title("Production Validation")
st.caption("A simulated production run on one gun: electrode wear with tip dressing, a current stepper, a new "
           "steel-coil lot part-way through, and injected faults. Monitors are trained on the early welds and "
           "tested on the later ones, so the test contains wear and surface conditions never seen in training.")
design = ui.design_controls(expanded=False)
ui.reset_buttons()
ui.sidebar_footer()

with st.form("campaign"):
    c1, c2, c3, c4 = st.columns(4)
    n = c1.number_input("Welds", 200, 3000, 1000, 100)
    dress = c2.number_input("Tip dress every", 50, 600, 200, 10)
    step = c3.slider("Current stepper [% per dress interval]", 0.0, 25.0, 12.0, 0.5)
    growth = c4.slider("Face growth [µm per weld]", 0.0, 8.0, 4.0, 0.25)
    c5, c6, c7, c8 = st.columns(4)
    resid = c5.slider("Growth left after dressing [mm]", 0.0, 0.3, 0.09, 0.01)
    lot = c6.slider("New coil lot: surface factor", 0.6, 2.0, 1.4, 0.05)
    lot_at = c7.number_input("Lot change at weld", 0, 3000, 600, 50)
    train = c8.slider("Training fraction (early welds)", 0.2, 0.7, 0.4, 0.05)
    c9, c10, c11, c12 = st.columns(4)
    p_low = c9.slider("P(low current)", 0.0, 0.2, 0.07, 0.01)
    p_exp = c10.slider("P(expulsion-prone)", 0.0, 0.2, 0.05, 0.01)
    p_sh = c11.slider("P(shunting)", 0.0, 0.2, 0.06, 0.01)
    seed = c12.number_input("Campaign seed", 0, 999, 7)
    go_btn = st.form_submit_button("Run production campaign", type="primary")

camp = Campaign(n_welds=int(n), dress_every=int(dress), stepper_pct=step, growth_mm_per_weld=growth / 1000,
                residual_growth_mm=resid, lot_surface=lot, lot_change_at=int(lot_at), train_fraction=train,
                p_low_current=p_low, p_expulsion=p_exp, p_shunt=p_sh, seed=int(seed))


@st.cache_data(show_spinner=False)
def do(cd, dd):
    c = Campaign(**cd)
    df = run_campaign(c, SensorDesign(**dd))
    df2, res, imp, ntr = evaluate(df, c.train_fraction)
    mt = pd.DataFrame([r.metrics() for r in res.values()])
    conf = {k: r.confusion() for k, r in res.items()}
    return df2, mt, conf, imp, ntr


if go_btn or "val_ready" in st.session_state or st.query_params.get("run") == "1":
    st.session_state["val_ready"] = True
    with st.spinner("Simulating the production run (≈15 s for 1000 welds)..."):
        df, mt, conf, imp, ntr = do(asdict(camp), asdict(design))

    test = df.iloc[ntr:]
    ui.kpi_row([("Welds (train / test)", f"{ntr} / {len(df)-ntr}", ""),
                ("Defects in test", f"{(test.label > 0).sum()} ({(test.label > 0).mean()*100:.1f} %)", ""),
                ("False alarms: A / B / C", " / ".join(f"{x*100:.1f}%" for x in mt.false_alarm_rate), "share of good welds flagged"),
                ("Undersized missed: A / B / C", " / ".join(f"{x*100:.1f}%" for x in mt.undersized_missed), ""),
                ("Expulsion recall: A / B / C", " / ".join(f"{x*100:.0f}%" for x in mt.expulsion_recall), "")])

    t1, t2, t3, t4 = st.tabs(["Monitor comparison", "Drift & baseline", "Electrode health", "Data"])
    with t1:
        show = mt.copy()
        for c in show.columns[1:]:
            show[c] = (show[c] * 100).round(1).astype(str) + " %"
        st.dataframe(show, hide_index=True, use_container_width=True)
        fig = go.Figure()
        for k, (col, lab) in enumerate([("false_alarm_rate", "false-alarm rate"), ("undersized_missed", "undersized missed"),
                                         ("defect_recall", "defect recall"), ("expulsion_recall", "expulsion recall")]):
            fig.add_trace(go.Bar(x=mt["monitor"], y=mt[col] * 100, name=lab, marker_color=ui.SERIES[k]))
        ui.style(fig, "Test-set performance (welds never seen in training)", "", "[%]", height=360)
        fig.update_layout(barmode="group", hovermode="closest")
        st.plotly_chart(fig, use_container_width=True)
        cc = st.columns(3)
        for c, (k, m) in zip(cc, conf.items()):
            c.markdown(f"**{mt.monitor.iloc[list(conf).index(k)]}**")
            c.dataframe(m, use_container_width=True)
        with st.expander("Feature importance of the drift-aware random forest"):
            fig = go.Figure(go.Bar(x=imp.values[:14][::-1], y=imp.index[:14][::-1], orientation="h", marker_color=ui.TEAL))
            ui.style(fig, "", "importance", "", height=420, legend=False)
            st.plotly_chart(fig, use_container_width=True)

    with t2:
        feat = st.selectbox("Feature", ["R_end", "R_beta", "Q_J", "t_beta_ms", "post_drop", "R_init", "I_rms_kA"], index=0)
        fig = go.Figure()
        colors = {"good": "#9aa5ab", "undersized": ui.AMBER, "expelled": ui.CRIMSON}
        for lab_name, g in df.groupby("label_name"):
            fig.add_trace(go.Scattergl(x=g["weld"], y=g[feat], mode="markers", name=lab_name,
                                       marker=dict(size=4 if lab_name == "good" else 6, color=colors[lab_name])))
        if f"base_{feat}" in df:
            fig.add_trace(go.Scatter(x=df["weld"], y=df[f"base_{feat}"], name="rolling baseline (monitor C)",
                                     line=dict(color=ui.TEAL, width=2)))
        fig.add_vrect(x0=0, x1=ntr, fillcolor="#eef4f5", line_width=0, layer="below", annotation_text="training period", annotation_position="top left")
        for k in range(dress, len(df), dress):
            fig.add_vline(x=k, line=dict(color="#d6dbde", width=1))
        fig.add_vline(x=camp.lot_change_at, line=dict(color=ui.SLATE, dash="dash"), annotation_text="new coil lot")
        ui.style(fig, f"{feat} over the production run (grey lines: tip dressing)", "weld number", feat, height=430)
        fig.update_layout(hovermode="closest")
        st.plotly_chart(fig, use_container_width=True)
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=df["weld"], y=df["nugget_mm"], mode="markers", marker=dict(size=4, color=ui.SLATE), name="nugget"))
        fig.add_hline(y=4.0, line=dict(color=ui.CRIMSON, dash="dash"), annotation_text="4√t")
        ui.style(fig, "True nugget diameter (process model)", "weld number", "mm", height=300)
        st.plotly_chart(fig, use_container_width=True)

    with t3:
        c1, c2 = st.columns(2)
        with c1:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Scatter(x=df["weld"], y=df["health_index"], name="health index (baseline R_end / post-dress)",
                                     line=dict(color=ui.TEAL, width=2)), secondary_y=False)
            fig.add_trace(go.Scatter(x=df["weld"], y=df["face_mm"], name="true face diameter",
                                     line=dict(color=ui.AMBER, dash="dash")), secondary_y=True)
            ui.style(fig, "Electrode health index vs true face diameter", "weld number", "health index", height=380)
            fig.update_yaxes(title_text="face diameter [mm]", secondary_y=True)
            fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.2, x=0, xanchor="left"), margin=dict(b=90))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            g = df.iloc[ntr:]
            r = np.corrcoef(g["health_index"], g["face_mm"])[0, 1]
            fig = go.Figure(go.Scattergl(x=g["face_mm"], y=g["health_index"], mode="markers",
                                         marker=dict(size=4, color=ui.TEAL)))
            ui.style(fig, f"Test welds: health index vs face diameter (r = {r:.2f})", "face diameter [mm]", "health index", height=380, legend=False)
            st.plotly_chart(fig, use_container_width=True)
        st.markdown("The baseline the monitor keeps for drift removal is itself a measurement: as the face grows, "
                    "current density falls and the end-of-weld resistance level drops. A tip-dress request can be "
                    "issued when the index falls below a threshold, instead of dressing on a fixed count.")

    with t4:
        st.dataframe(df.head(300), use_container_width=True)
        st.download_button("Download per-weld test data (CSV)", df.to_csv(index=False), "production_run.csv", "text/csv")
else:
    st.info("Set the campaign and press **Run production campaign**.")
