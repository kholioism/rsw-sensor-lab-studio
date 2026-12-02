# RSW Sensor Lab Studio

Design and simulation workbench for **inline nugget-quality monitoring of resistance spot welds**
(GUC Sensing Technology Design Project — Khalid Waleed 58-2224, Mohamed Hany 58-12855, Sherif Essam 58-8518).

Three sensing channels — Rogowski-coil current, electrode voltage, piezoresistive force — feed a
two-time-scale dynamic-resistance estimator and a drift-aware weld classifier (good / undersized / expelled).

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Deploy: push this folder to a GitHub repository and create an app on Streamlit Community Cloud with `app.py` as
the entry point.

## Pages

| Page | Purpose |
| --- | --- |
| Weld Simulator | one weld through the process model and the sensor chain; scenario presets |
| Sensor Designer | coil, voltage taps, ADC and diaphragm figures of merit with warnings |
| Parameter Sweeps | 12 one-variable sweeps (Milestone 3), CSV export |
| Production Validation | simulated production run, three monitors compared on unseen welds (Milestone 4) |
| Theory & References | equations, assumptions, sources |

URL parameters (used for reproducible screenshots): `/weld_sim?preset=2`, `/sweeps?sweep=loop`, `/validation?run=1`.

## Code layout

```
core/process.py    lumped weld process model (R(t), nugget, expulsion, wear, shunting), MFDC current waveform
core/sensors.py    Rogowski coil, voltage taps, ADC, piezoresistive diaphragm, RLS and two-scale estimators
core/features.py   14 per-weld features
core/monitor.py    production campaign, rolling baseline, monitors A/B/C, metrics, health index
core/sweeps.py     the 12 Milestone 3 sweeps
core/ui.py         shared Streamlit widgets and plot style
views/*.py         the six pages
tools/m4_validate.py   regenerates all Milestone 4 test data:  python tools/m4_validate.py out_dir
tools/m4_figures.py    Milestone 4 figures from that data:       python tools/m4_figures.py out_dir fig_dir
```

## Model status

The process model is lumped and phenomenological, tuned to a plausible weld lobe for 2 x 1.0 mm steel with a
6 mm face. It is meant for design trade-off studies, not as a calibrated prediction for a particular steel or gun.
The piezoresistive diaphragm uses the same plate equations as the course Sensor Lab Studio
(github.com/AARoushdy/sensor-lab-studio).
