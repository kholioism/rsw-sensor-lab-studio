"""Milestone 4 validation: sensor-level accuracy and system-level classification test data.

Writes CSV / JSON results to the output folder given as argv[1].
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from core.process import WeldSchedule, simulate_process, label_welds          # noqa: E402
from core.sensors import SensorDesign, acquire                               # noqa: E402
from core.features import extract, FEATURES                                  # noqa: E402
from core.sweeps import r_errors, current_error                              # noqa: E402
from core.monitor import Campaign, run_campaign, evaluate                    # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
res = {}
t00 = time.time()

# ---------------------------------------------------------------- 1. sensor-level test set
rng = np.random.default_rng(2026)
n = 240
b = WeldSchedule().to_batch(n)
b["current_kA"] = rng.uniform(6.5, 13.0, n)
b["force_kN"] = rng.uniform(2.2, 3.8, n)
b["face_mm"] = rng.uniform(6.0, 7.2, n)
b["surface"] = np.exp(rng.normal(0, 0.25, n))
b["shunt"] = np.where(rng.random(n) < 0.15, rng.uniform(0.1, 0.35, n), 0.0)
b["seed"] = np.arange(n, dtype=float) + 50000
d = SensorDesign()
t0 = time.time()
pr = simulate_process(b)
acq = acquire(b, pr, d, np.random.default_rng(1))
t_acq = time.time() - t0
err = r_errors(acq, b)
wav, irms = current_error(acq)
f_est = extract(acq, b, "R_comp")
f_true = extract(acq, b, "R_true")
lab = label_welds(pr, b["sheet_mm"])
L_hat = np.array([np.nanmedian(acq["L_slow"][j][acq["on"][j] & (acq["t"] > 0.06)]) for j in range(n)]) * 1e9
L_true = acq["L_eff"] * 1e9
F_set = b["force_kN"]
F_meas = f_est[:, FEATURES.index("F_mean_kN")]
tb_err = f_est[:, FEATURES.index("t_beta_ms")] - f_true[:, FEATURES.index("t_beta_ms")]
Rb_err = f_est[:, FEATURES.index("R_beta")] - f_true[:, FEATURES.index("R_beta")]
# expulsion timing: steepest drop location vs true expulsion time
exp_idx = np.where(pr.expelled)[0]
from core.sensors import block_mean  # noqa: E402
Rb = block_mean(acq["R_comp"], acq["fs"]) * 1e6
t_drop = []
for j in exp_idx:
    r = Rb[j]; d2 = r[2:] - r[:-2]
    k = np.nanargmin(np.where(np.arange(len(d2)) > 25, d2, np.nan))
    t_drop.append((k + 1.5) - pr.t_expulsion[j] * 1e3)
t_drop = np.array(t_drop)

sens = pd.DataFrame(dict(weld=np.arange(n), I_set_kA=b["current_kA"], force_kN=F_set, face_mm=b["face_mm"],
                         surface=b["surface"], shunt=b["shunt"], nugget_mm=pr.nugget_mm, label=lab,
                         Rerr_pointwise=err["point-wise v/i"], Rerr_period=err["period mean"],
                         Rerr_RLS=err["single RLS"], Rerr_twoscale=err["two-scale (ours)"],
                         Irms_err_pct=irms, Iwave_err_pct=wav, L_true_nH=L_true, L_hat_nH=L_hat,
                         F_err_pct=(F_meas - F_set) / F_set * 100, tbeta_err_ms=tb_err, Rbeta_err_uOhm=Rb_err))
sens.to_csv(f"{out}/sensor_level_test.csv", index=False)


def q(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return dict(mean=float(np.mean(x)), median=float(np.median(x)), p95=float(np.percentile(np.abs(x), 95)),
                max=float(np.max(np.abs(x))), std=float(np.std(x)), n=int(len(x)))


res["sensor_level"] = dict(
    n_welds=n, labels=dict(good=int((lab == 0).sum()), undersized=int((lab == 1).sum()), expelled=int((lab == 2).sum())),
    R_err_uOhm={k: q(v) for k, v in err.items()},
    Irms_err_pct=q(irms), Iwave_err_pct=q(wav), L_err_nH=q(L_hat - L_true), F_err_pct=q((F_meas - F_set) / F_set * 100),
    tbeta_err_ms=q(tb_err), Rbeta_err_uOhm=q(Rb_err), expulsion_time_err_ms=q(t_drop) if len(t_drop) else None,
    compute_s_per_weld=t_acq / n)
print("sensor-level done", round(time.time() - t00, 1), flush=True)
json.dump(res, open(f"{out}/sensor_level_summary.json", "w"), indent=1)
if len(sys.argv) > 2 and sys.argv[2] == "sensor-only":
    sys.exit(0)


# ---------------------------------------------------------------- 2. system level: seeds
def campaign_metrics(c, d, tag):
    df = run_campaign(c, d)
    df2, ev, imp, ntr = evaluate(df, c.train_fraction)
    rows = []
    for k, r in ev.items():
        m = r.metrics(); m.update(tag=tag, seed=c.seed, monitor_key=k,
                                  n_test=int(len(df) - ntr), n_test_defects=int((df.label.iloc[ntr:] > 0).sum()))
        rows.append(m)
    hi = df2.iloc[ntr:]
    hc = float(np.corrcoef(hi["health_index"], hi["face_mm"])[0, 1])
    return rows, df2, ev, imp, hc


all_rows = []
health = []
for s in range(5):
    c = Campaign(seed=7 + s)
    rows, df2, ev, imp, hc = campaign_metrics(c, SensorDesign(), "baseline")
    all_rows += rows; health.append(hc)
    if s == 0:
        df2.to_csv(f"{out}/production_run_seed7.csv", index=False)
        for k, r in ev.items():
            r.confusion().to_csv(f"{out}/confusion_{k}_seed7.csv")
        imp.to_csv(f"{out}/feature_importance_seed7.csv")
    print("seed", s, round(time.time() - t00, 1), flush=True)
res["health_corr"] = health

# ---------------------------------------------------------------- 3. robustness / ablation (3 seeds each)
configs = [
    ("noise x3", Campaign(), SensorDesign(v_noise_mv=9.0, coil_noise_mv=6.0)),
    ("noise x10", Campaign(), SensorDesign(v_noise_mv=30.0, coil_noise_mv=20.0)),
    ("loop 150 cm2", Campaign(), SensorDesign(tap_loop_cm2=150.0)),
    ("period-mean estimator, loop 150 cm2", Campaign(), SensorDesign(tap_loop_cm2=150.0, estimator="period mean")),
    ("no drift (control)", Campaign(growth_mm_per_weld=0.0, residual_growth_mm=0.0, lot_surface=1.0, stepper_pct=0.0), SensorDesign()),
    ("no shunting faults", Campaign(p_shunt=0.0), SensorDesign()),
]
for tag, c0, d0 in configs:
    for s in range(3):
        c = Campaign(**{**c0.__dict__, "seed": 7 + s})
        rows, *_ = campaign_metrics(c, d0, tag)
        all_rows += rows
    print(tag, round(time.time() - t00, 1), flush=True)

sysdf = pd.DataFrame(all_rows)
sysdf.to_csv(f"{out}/system_level_runs.csv", index=False)
cols = ["accuracy", "false_alarm_rate", "undersized_missed", "expulsion_recall", "defect_recall"]
summ = sysdf.groupby(["tag", "monitor"])[cols].agg(["mean", "std"])
summ.to_csv(f"{out}/system_level_summary.csv")
json.dump(res, open(f"{out}/sensor_level_summary.json", "w"), indent=1)
print(summ.round(3).to_string())
print("total", round(time.time() - t00, 1))
