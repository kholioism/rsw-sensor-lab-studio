import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import ui
from core.sensors import rogowski, diaphragm

ui.inject_css()
st.title("Sensor Designer")
st.caption("Size each sensing channel. Figures of merit and warnings update with the sidebar parameters.")
sched = ui.process_controls(expanded=False)
d = ui.design_controls(expanded=True)
ui.reset_buttons()
ui.sidebar_footer()

tab1, tab2, tab3, tab4 = st.tabs(["Rogowski coil", "Voltage taps", "Acquisition", "Force sensor"])

# ------------------------------------------------------------------ Rogowski
with tab1:
    c = rogowski(d.coil_N, d.coil_r_in_mm, d.coil_r_out_mm, d.coil_h_mm, d.coil_r_term)
    from core.process import current_waveform
    _b = sched.to_batch(1); _b["seed"] = np.array([1.0])
    _t = np.arange(0, (sched.pre_ms + sched.weld_ms + sched.post_ms) * 1e-3, 5e-6)
    _, _didt = current_waveform(_b, _t)
    didt_pk_per_kA = np.max(np.abs(_didt)) / sched.current_kA      # A/s per kA of set current
    peak = c["M"] * didt_pk_per_kA * sched.current_kA
    ui.kpi_row([("Mutual inductance M", f"{c['M']*1e6:.3f} µH", "µ0 N h ln(b/a) / 2π"),
                ("Sensitivity", f"{c['sens_mV_per_kA_per_ms']:.0f} mV/(kA/ms)", "coil output per unit di/dt"),
                ("Self inductance", f"{c['Lc']*1e3:.2f} mH", "µ0 N² h ln(b/a) / 2π"),
                ("Coil bandwidth", f"{c['f_bw']/1e3:,.0f} kHz", "(R_term + R_wire) / 2π L_c"),
                ("Peak output (est.)", f"{peak:.2f} V", "at the current rise; must stay inside the ADC range")])
    if peak > 0.9 * d.v_range:
        st.error(f"Coil output reaches {peak:.2f} V: too close to the ±{d.v_range:.1f} V ADC range. Reduce N or the core height.")
    if c["f_bw"] < 20 * 2000:
        st.warning("Coil bandwidth is below 20 × the 2 kHz ripple: the ripple edges will be rounded and the current "
                   "phase will lag the voltage channel.")
    col1, col2 = st.columns(2)
    with col1:
        Ik = np.linspace(4, 16, 60)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=Ik, y=c["M"] * didt_pk_per_kA * Ik, name="peak coil output", line=dict(color=ui.TEAL, width=2.2)))
        fig.add_hline(y=d.v_range, line=dict(color=ui.CRIMSON, dash="dash"), annotation_text="ADC limit")
        ui.style(fig, "Peak coil output vs set current (rise + ripple)", "set current [kA]", "e_peak [V]", height=340)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        f = np.geomspace(10, 2e6, 300)
        h_coil = 1 / np.sqrt(1 + (f / c["f_bw"]) ** 2)
        fc_aa = d.aa_ratio * d.fs_khz * 1e3
        h_aa = 1 / np.sqrt(1 + (f / fc_aa) ** 8)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=f, y=20 * np.log10(h_coil), name="coil (L/R)", line=dict(color=ui.SLATE, dash="dash")))
        fig.add_trace(go.Scatter(x=f, y=20 * np.log10(h_aa), name="anti-alias (4th order)", line=dict(color=ui.AMBER, dash="dot")))
        fig.add_trace(go.Scatter(x=f, y=20 * np.log10(h_coil * h_aa), name="current channel", line=dict(color=ui.TEAL, width=2.2)))
        for k in (1, 3, 5):
            fig.add_vline(x=2000 * k, line=dict(color="#d6dbde", width=1))
        fig.update_xaxes(type="log")
        ui.style(fig, "Frequency response (grey lines: ripple harmonics)", "frequency [Hz]", "gain [dB]", height=340)
        fig.update_yaxes(range=[-60, 5])
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Why a Rogowski coil?** It is air-cored, so it cannot saturate at tens of kA, is galvanically "
                "isolated from the secondary circuit, clamps around the gun arm without breaking it, and is the coil "
                "type standardised for welding-current measurement (ISO 17657-3). Its output is di/dt, which our "
                "estimator uses directly as the regressor for the inductive voltage.")

# ------------------------------------------------------------------ Voltage taps
with tab2:
    L = d.l_per_cm2_nh * d.tap_loop_cm2 * 1e-9
    I = sched.current_kA * 1e3
    slope = 2 * sched.ripple_pp * I * 2000
    v_ind = L * slope
    v_res = 100e-6 * I
    ui.kpi_row([("Tap-loop inductance L_eff", f"{L*1e9:.0f} nH", "coupling × enclosed area"),
                ("Resistive voltage (100 µΩ)", f"{v_res*1e3:.0f} mV", "R i at the set current"),
                ("Inductive voltage (ripple)", f"{v_ind*1e3:.0f} mV", "L di/dt on the ripple slopes"),
                ("Inductive / resistive", f"{v_ind/v_res*100:.0f} %", "share of the raw voltage that is not resistance")])
    A = np.linspace(0, 250, 100)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=A, y=d.l_per_cm2_nh * A * 1e-9 * slope / v_res * 100, name="inductive / resistive",
                             line=dict(color=ui.AMBER, width=2.2)))
    fig.add_vline(x=d.tap_loop_cm2, line=dict(color=ui.TEAL, dash="dash"), annotation_text="current design")
    ui.style(fig, "How much of the raw electrode voltage is inductive, vs loop area", "enclosed loop area [cm²]", "[%]", height=330)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("Twisting the tap leads and running them along the arm reduces the loop area, but some area always "
                "remains because the taps sit on the electrode holders, inside the secondary loop. The two-scale "
                "estimator removes what is left; see the *loop area* sweep.")

# ------------------------------------------------------------------ Acquisition
with tab3:
    fs = d.fs_khz * 1e3
    lsb = 2 * d.v_range / 2 ** d.adc_bits
    I = sched.current_kA * 1e3
    ui.kpi_row([("Samples per ripple period", f"{fs/2000:.1f}", "ripple at 2 × 1 kHz inverter"),
                ("Anti-alias cut-off", f"{d.aa_ratio*fs/1e3:.1f} kHz", ""),
                ("Voltage LSB", f"{lsb*1e6:.0f} µV", "2 V_range / 2^bits"),
                ("R resolution per sample", f"{lsb/I*1e6:.3f} µΩ", "LSB / I  (before averaging)"),
                ("Estimator load", f"{40*fs/1e6:.2f} Mflop/s", "≈ 40 flop per sample: fits a small MCU")])
    st.markdown("The estimator needs the 2 kHz ripple slopes to separate R from L, so the sampling rate must "
                "resolve the ripple (≥ 10 samples per period). The *sample rate* sweep shows where the error flattens.")

# ------------------------------------------------------------------ Force
with tab4:
    A_cyl = np.pi / 4 * (d.cyl_bore_mm * 1e-3) ** 2
    p_work = sched.force_kN * 1e3 / A_cyl / 1e3
    g = diaphragm(d.pr_a_um, d.pr_h_um, d.pr_vs, 600.0, doping=d.pr_doping)
    ui.kpi_row([("Sensitivity", f"{g['sens_mv_per_kpa']:.3f} mV/kPa", "full bridge, p-type Si"),
                ("Full-scale output (600 kPa)", f"{g['fso_mv']:.0f} mV", ""),
                ("Edge stress at 600 kPa", f"{g['stress_fs_mpa']:.0f} MPa", "keep below ~300 MPa for Si"),
                ("w0/h at 600 kPa", f"{g['w0_over_h']:.3f}", "linear plate theory valid below ~0.5"),
                ("Resonance f1", f"{g['f1_khz']:.0f} kHz", "clamped square plate"),
                ("Force resolution", f"{g['detect_kpa']*1e3*A_cyl:.2f} N", "noise-limited, via the cylinder area")])
    ui.kpi_row([("Cylinder pressure at set force", f"{p_work:.0f} kPa", f"F / A_cyl, bore {d.cyl_bore_mm:.0f} mm"),
                ("Gauge factor", f"{g['gauge_factor']:.0f}", f"Kanda trend at N = {d.pr_doping:.1e} cm⁻³"),
                ("Noise", f"{g['noise_mv']*1e3:.1f} µV rms", "Johnson + amplifier, 2 kHz bandwidth")])
    if g["stress_fs_mpa"] > 300:
        st.error("Edge stress above 300 MPa at 600 kPa: overload / fracture risk for silicon. Thicken the diaphragm.")
    if g["w0_over_h"] > 0.5:
        st.warning("Large deflection: output becomes non-linear. Thicken the diaphragm or reduce a.")
    if p_work > 600:
        st.error("Working pressure exceeds the 600 kPa range. Use a larger bore.")
    p = np.linspace(0, 600, 100)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p, y=g["sens_mv_per_kpa"] * p, name="bridge output", line=dict(color=ui.TEAL, width=2.2)))
    fig.add_vrect(x0=1.5e3 / A_cyl / 1e3, x1=min(5e3 / A_cyl / 1e3, 600), fillcolor="#e8f2f3", line_width=0, layer="below",
                  annotation_text="1.5–5 kN band", annotation_position="top left")
    fig.add_vline(x=p_work, line=dict(color=ui.CRIMSON, dash="dash"), annotation_text="set force")
    ui.style(fig, "Bridge output vs cylinder pressure", "pressure [kPa]", "V_out [mV]", height=330)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("This is the Milestone 1 sensor (a = 1000 µm, h = 40 µm, Vs = 5 V, full bridge, 0–600 kPa). "
                "Milestone 1 did not record the doping; N = 5.2×10¹⁸ cm⁻³ reproduces its 0.342 mV/kPa. Mounted on "
                "the gun's pneumatic cylinder, it reads the electrode force as F = p·A_cyl. The arm and piston "
                "low-pass the force seen at the electrode; see the *coupling bandwidth* sweep.")
