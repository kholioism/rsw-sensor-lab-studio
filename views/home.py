import streamlit as st

from core import ui

ui.inject_css()
st.markdown("""
<div class="hero">
  <h1>RSW Sensor Lab Studio</h1>
  <p>Design and simulation workbench for inline nugget-quality monitoring of resistance spot welds:
  Rogowski-coil current, electrode voltage and piezoresistive force, a drift-aware weld classifier,
  and the trade-offs behind every design parameter.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("##### Signal chain")
cols = st.columns([1, 0.12, 1, 0.12, 1, 0.12, 1])
boxes = [
    ("1 · Sense", "Rogowski coil on the gun arm (di/dt) · twisted voltage taps on the electrode holders "
                  "(v = R i + L di/dt) · piezoresistive pressure sensor on the cylinder (force)."),
    ("2 · Condition", "Anti-alias filters · synchronous 16-bit ADC at 20 kHz · digital integration of the "
                      "coil with pre-weld offset nulling and a two-point zero after the weld."),
    ("3 · Estimate", "Two-time-scale estimator: slow RLS tracks the tap-loop inductance L, the "
                     "inductance-compensated voltage gives R(t) every ripple period (0.5 ms)."),
    ("4 · Decide", "Features per weld (initial drop, β-peak, post-peak fall, steepest drop, heat Q, force dip) "
                   "→ residuals against a rolling baseline → random forest: good / undersized / expelled."),
]
for k, (h, txt) in enumerate(boxes):
    with cols[2 * k]:
        st.markdown(f'<div class="card"><h4>{h}</h4><div class="small">{txt}</div></div>', unsafe_allow_html=True)
    if k < 3:
        cols[2 * k + 1].markdown("<div style='text-align:center;font-size:1.8rem;color:#0f5e66;padding-top:2.2rem'>→</div>",
                                 unsafe_allow_html=True)

st.markdown("##### What each page does")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown('<div class="card"><h4>Weld Simulator</h4><div class="small">Run one weld through the process '
                'model and the full sensor chain. Compare the true dynamic resistance with four estimators, see '
                'the nugget grow, and watch expulsion appear in R and in force.</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="card"><h4>Sensor Designer</h4><div class="small">Size the Rogowski coil, the '
                'voltage taps, the ADC and the piezoresistive diaphragm. Live figures of merit and warnings '
                '(clipping, overstress, bandwidth).</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="card"><h4>Parameter Sweeps</h4><div class="small">Sweep one design variable over '
                'a range and plot sensitivity, error and robustness metrics. Export every sweep as CSV.</div></div>',
                unsafe_allow_html=True)
c4, c5, c6 = st.columns(3)
with c4:
    st.markdown('<div class="card"><h4>Production Validation</h4><div class="small">Simulate a production run '
                'with electrode wear, tip dressing, a current stepper, a coil-lot change and injected faults. '
                'Train on early welds, test on later ones, compare three monitors.</div></div>', unsafe_allow_html=True)
with c5:
    st.markdown('<div class="card"><h4>Theory & References</h4><div class="small">The equations behind every '
                'model, the assumptions, and the literature they come from.</div></div>', unsafe_allow_html=True)
with c6:
    st.markdown('<div class="card"><h4>Project</h4><div class="small">Inline nugget-quality monitoring of '
                'resistance spot welds in automotive body-in-white production · Sensing Technology Design '
                'Project, GUC · Khalid Waleed (58-2224), Mohamed Hany (58-12855), Sherif Essam (58-8518).'
                '</div></div>', unsafe_allow_html=True)

st.info("Parameters set in the sidebar of any page are shared across pages, so a design tuned in the "
        "Sensor Designer is the one used in the Weld Simulator, the sweeps and the production validation.")
ui.sidebar_footer()
