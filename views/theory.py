import streamlit as st
from core import ui

ui.inject_css()
st.title("Theory & References")
ui.sidebar_footer()

st.markdown(r"""
### 1. Process model (lumped, phenomenological)
The weld zone is one thermal node with normalised temperature $\theta$ (0 = ambient, 1 = melting):

$$\frac{d\theta}{dt} = \kappa\,\frac{i_w^2\,(R_\text{bulk} + 0.6\,R_\text{contact})}{A_c\,2t} - b\,\theta,\qquad i_w = (1-s)\,i$$

* bulk resistance $R_\text{bulk} = k\,\rho(\theta)\,t_\text{eff}/A_c$ with $\rho$ rising ≈ 8× up to melting (β-peak);
* contact resistance $R_\text{c} = R_{c0}\,s_f\,(F_0/F)^{0.7}\,e^{-\theta/\theta_c}$ collapses as asperities soften (initial drop);
* after melting, excess heat grows the nugget, $d(d_n^2)/dt \propto \dot\theta_\text{excess}$, the contact area follows the
  nugget and the electrodes indent, so R falls after the β-peak;
* expulsion when $d_n > 0.95\,d_e\,(F/F_0)^{0.6}$: R drops 17 %, force dips 9 % and recovers in ≈ 8 ms;
* shunting: a fraction $s$ of the gun current bypasses the weld, so both heating and v/i fall.

The constants were tuned so the model reproduces a plausible weld lobe for 2 × 1.0 mm steel with a 6 mm face
(≈ 7.5 kA for a 4√t nugget, expulsion from ≈ 11.5 kA) and the textbook DR-curve shape. It is a teaching model for
trade-off studies, **not** a calibrated prediction of a particular steel.

### 2. Current: Rogowski coil
$$M = \frac{\mu_0 N h}{2\pi}\ln\frac{b}{a},\qquad e = M\frac{di}{dt},\qquad L_c = \frac{\mu_0 N^2 h}{2\pi}\ln\frac{b}{a},\qquad f_\text{bw} = \frac{R_\text{term}}{2\pi L_c}$$
Current is recovered by digital integration. The offset is estimated over the 20 ms squeeze window, and because the
current is zero again after the weld, any residual at the end of the record is integrator drift and is removed as a ramp.

### 3. Voltage and the two-time-scale estimator
The taps enclose part of the secondary loop, so $v = R\,i + L\,di/dt$ with $L = c\cdot A_\text{loop}$.
* **Slow loop:** RLS with forgetting factor $\lambda_L \approx 0.9998$ (memory ≈ 250 ms) fits $[R, L]$; only $\hat L$ is kept.
* **Fast loop:** $\hat R_k = \sum (v - \hat L\,\dot{\hat i}) / \sum \hat i$ over one ripple period (0.5 ms).

The coil output itself is the $di/dt$ regressor, so no numerical differentiation is needed.

### 4. Force: piezoresistive diaphragm (Milestone 1 sensor)
$$\sigma = 0.3078\,p\,(a/h)^2,\quad \varepsilon = \sigma(1-\nu^2)/E,\quad V_\text{out} = V_s\,GF\,\varepsilon,\quad
f_1 = \frac{35.99}{2\pi a^2}\sqrt{\frac{D}{\rho h}}$$
Same equations as the course Sensor Lab Studio (p-type ⟨110⟩ Si, Kanda doping trend). The sensor reads cylinder pressure,
$F = p\,A_\text{cyl}$; the arm/piston path is a 2nd-order low-pass of bandwidth $f_\text{mech}$.

### 5. Drift-aware decision
Features per weld → residuals against a rolling median of the last 25 welds the monitor accepted, reset to the post-dress
reference at each tip dressing → random forest (good / undersized / expelled). The baseline level gives an electrode
health index.

### References
1. Su, Z.-W., Xia, Y.-J., Shen, Y., Li, Y.-B. (2020). A novel real-time measurement method for dynamic resistance signal in MFDC resistance spot welding. *Meas. Sci. Technol.* 31, 055011.
2. Summerville, C., Adams, D., Compston, P., Doolan, M. (2017). Process monitoring of resistance spot welding using the dynamic resistance signature. *Welding Journal* 96(11), 403–412.
3. Xing, B. (2018). Monitoring and characterization of abnormal process conditions in resistance spot welding. PhD thesis, ANU.
4. Stavropoulos, P., Sabatakakis, K. (2024). Quality assurance in resistance spot welding. *Metals* 14(2), 185.
5. ISO 17657-3:2005. Resistance welding — Welding current measurement — Part 3: Current sensing coil.
6. ISO 22829:2017. Resistance welding equipment — Integrated transformer-rectifier units for welding guns operating at 1000 Hz.
7. Kanda, Y. (1982). A graphical representation of the piezoresistance coefficients in silicon. *IEEE Trans. Electron Devices* 29(1), 64–70.
8. Roushdy, A. (2026). Sensor Lab Studio (course reference application). github.com/AARoushdy/sensor-lab-studio.
""")
