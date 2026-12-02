"""Parameter sweeps: vary one design variable, simulate welds, report performance metrics."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .process import WeldSchedule, simulate_process, min_nugget
from .sensors import SensorDesign, acquire, block_mean, rogowski, diaphragm

EST_COLS = {"point-wise v/i": "R_pt", "period mean": "R_avg", "single RLS": "R_rls", "two-scale (ours)": "R_comp"}


def r_errors(acq, b):
    """RMS error [uOhm] of each estimator vs the true R, on 1 ms means over the weld (from 2 ms after start)."""
    fs = acq["fs"]
    Rt = block_mean(np.where(acq["gate"], acq["R_true"], np.nan), fs)
    m = Rt.shape[1]
    tb = np.arange(m) + 0.5
    rel = tb[None, :] - b["pre_ms"][:, None]
    win = (rel >= 2) & (rel < b["weld_ms"][:, None] - 1)
    out = {}
    for name, col in EST_COLS.items():
        Re = block_mean(acq[col], fs)
        e = np.where(win, (Re - Rt) * 1e6, np.nan)
        out[name] = np.sqrt(np.nanmean(e ** 2, axis=1))
    return out


def current_error(acq):
    on = acq["on"]
    e = np.where(on, acq["i_hat"] - acq["i_true"], np.nan)
    ref = np.sqrt(np.nanmean(np.where(on, acq["i_true"], np.nan) ** 2, axis=1))
    rms = np.sqrt(np.nanmean(e ** 2, axis=1)) / ref * 100
    # error of the RMS current over the weld (what a weld monitor reports)
    irms_hat = np.sqrt(np.nanmean(np.where(on, acq["i_hat"], np.nan) ** 2, axis=1))
    return rms, (irms_hat - ref) / ref * 100


def _batch(sched: WeldSchedule, n, seed0=0):
    b = sched.to_batch(n)
    b["seed"] = np.arange(n, dtype=float) + seed0
    return b


@dataclass
class Sweep:
    key: str
    title: str
    var_label: str
    unit: str
    lo: float
    hi: float
    log: bool
    default_value: float
    run: Callable
    question: str = ""
    metrics: list = field(default_factory=list)
    integer: bool = False


# ----------------------------------------------------------------------------
# individual sweeps (each returns a long DataFrame: value, metric, series, y)
# ----------------------------------------------------------------------------
def _acq_sweep(values, design, sched, reps, set_design=None, set_sched=None, seed=0):
    # common random numbers: the same welds and the same noise realisation at every sweep point,
    # so the curve shows the effect of the parameter and not weld-to-weld scatter
    rows = []
    for v in values:
        rng = np.random.default_rng(seed)
        d = set_design(design, v) if set_design else design
        s = set_sched(sched, v) if set_sched else sched
        b = _batch(s, reps, seed0=100 + seed)
        pr = simulate_process(b)
        acq = acquire(b, pr, d, rng)
        rows.append((v, acq, b, pr, d))
    return rows


def sw_turns(values, design, sched, reps=4):
    rows = []
    for v, acq, b, pr, d in _acq_sweep(values, design, sched, reps, set_design=lambda d, v: d.copy(coil_N=float(v))):
        c = rogowski(v, d.coil_r_in_mm, d.coil_r_out_mm, d.coil_h_mm, d.coil_r_term)
        peak = np.nanmax(np.abs(acq["e"]))
        rms, irms = current_error(acq)
        rows += [dict(value=v, metric="Sensitivity [mV per kA/ms]", series="coil", y=c["sens_mV_per_kA_per_ms"]),
                 dict(value=v, metric="Peak coil output [V]", series="coil output", y=peak),
                 dict(value=v, metric="Peak coil output [V]", series="ADC limit", y=d.v_range),
                 dict(value=v, metric="Current waveform error [% rms]", series="Rogowski + integrator", y=float(np.mean(rms))),
                 dict(value=v, metric="Coil bandwidth [kHz]", series="coil", y=c["f_bw"] / 1e3)]
    return pd.DataFrame(rows)


def sw_leak(values, design, sched, reps=4):
    rows = []
    variants = [("no correction", False, False), ("pre-weld offset null", True, False),
                ("offset null + two-point zero (ours)", True, True)]
    for lab, null, zero in variants:
        for v, acq, b, pr, d in _acq_sweep(values, design, sched, reps,
                                           set_design=lambda d, v, n=null, z=zero: d.copy(integ_leak_s=float(v), offset_null=n, zero_end=z)):
            rms, irms = current_error(acq)
            rows += [dict(value=v, metric="RMS-current error [%]", series=lab, y=float(np.mean(np.abs(irms)))),
                     dict(value=v, metric="Current waveform error [% rms]", series=lab, y=float(np.mean(rms)))]
    return pd.DataFrame(rows)


def sw_loop(values, design, sched, reps=4):
    rows = []
    for v, acq, b, pr, d in _acq_sweep(values, design, sched, reps, set_design=lambda d, v: d.copy(tap_loop_cm2=float(v))):
        for k, e in r_errors(acq, b).items():
            rows.append(dict(value=v, metric="R estimation error [uOhm rms]", series=k, y=float(np.nanmean(e))))
        rows.append(dict(value=v, metric="Estimated L [nH]", series="two-scale estimate",
                         y=float(np.nanmedian(acq["L_slow"][acq["on"]]) * 1e9)))
        rows.append(dict(value=v, metric="Estimated L [nH]", series="true L_eff", y=float(acq["L_eff"][0] * 1e9)))
    return pd.DataFrame(rows)


def sw_lambda(values, design, sched, reps=4):
    rows = []
    for v, acq, b, pr, d in _acq_sweep(values, design, sched, reps, set_design=lambda d, v: d.copy(rls_lambda=float(v))):
        e = r_errors(acq, b)
        rows.append(dict(value=v, metric="R estimation error [uOhm rms]", series="single RLS (R and L together)", y=float(np.nanmean(e["single RLS"]))))
        rows.append(dict(value=v, metric="R estimation error [uOhm rms]", series="two-scale (ours)", y=float(np.nanmean(e["two-scale (ours)"]))))
        rows.append(dict(value=v, metric="Memory length [ms]", series="1/(1-lambda) samples", y=1e3 / ((1 - v) * acq["fs"])))
    return pd.DataFrame(rows)


def sw_lambda_L(values, design, sched, reps=4):
    rows = []
    for v, acq, b, pr, d in _acq_sweep(values, design, sched, reps, set_design=lambda d, v: d.copy(rls_lambda_L=float(v))):
        e = r_errors(acq, b)
        rows.append(dict(value=v, metric="R estimation error [uOhm rms]", series="two-scale (ours)", y=float(np.nanmean(e["two-scale (ours)"]))))
        Ls = acq["L_slow"][acq["on"]] * 1e9
        rows.append(dict(value=v, metric="L estimate spread [nH std]", series="two-scale", y=float(np.nanstd(Ls))))
    return pd.DataFrame(rows)


def sw_fs(values, design, sched, reps=4):
    rows = []
    for v, acq, b, pr, d in _acq_sweep(values, design, sched, reps, set_design=lambda d, v: d.copy(fs_khz=float(v))):
        for k, e in r_errors(acq, b).items():
            rows.append(dict(value=acq["fs"] / 1e3, metric="R estimation error [uOhm rms]", series=k, y=float(np.nanmean(e))))
        rows.append(dict(value=acq["fs"] / 1e3, metric="Estimator load [Mflop/s]", series="two-scale RLS (~40 flop/sample)",
                         y=40 * acq["fs"] / 1e6))
    return pd.DataFrame(rows)


def sw_bits(values, design, sched, reps=4):
    rows = []
    for v, acq, b, pr, d in _acq_sweep(values, design, sched, reps, set_design=lambda d, v: d.copy(adc_bits=float(round(v)))):
        e = r_errors(acq, b)
        rows.append(dict(value=round(v), metric="R estimation error [uOhm rms]", series="two-scale (ours)", y=float(np.nanmean(e["two-scale (ours)"]))))
        rms, irms = current_error(acq)
        rows.append(dict(value=round(v), metric="Current waveform error [% rms]", series="Rogowski + integrator", y=float(np.mean(rms))))
    return pd.DataFrame(rows)


def sw_vnoise(values, design, sched, reps=4):
    rows = []
    for v, acq, b, pr, d in _acq_sweep(values, design, sched, reps, set_design=lambda d, v: d.copy(v_noise_mv=float(v))):
        for k, e in r_errors(acq, b).items():
            rows.append(dict(value=v, metric="R estimation error [uOhm rms]", series=k, y=float(np.nanmean(e))))
    return pd.DataFrame(rows)


def sw_skew(values, design, sched, reps=4):
    rows = []
    for v, acq, b, pr, d in _acq_sweep(values, design, sched, reps, set_design=lambda d, v: d.copy(skew_us=float(v))):
        for k, e in r_errors(acq, b).items():
            rows.append(dict(value=v, metric="R estimation error [uOhm rms]", series=k, y=float(np.nanmean(e))))
    return pd.DataFrame(rows)


def sw_diaphragm(values, design, sched, reps=1):
    rows = []
    A = np.pi / 4 * (design.cyl_bore_mm * 1e-3) ** 2
    p_work = 3.0e3 / A / 1e3
    for v in values:
        g = diaphragm(design.pr_a_um, v, design.pr_vs, 600.0, doping=design.pr_doping)
        rows += [dict(value=v, metric="Sensitivity [mV/kPa]", series="full bridge", y=g["sens_mv_per_kpa"]),
                 dict(value=v, metric="Max stress at 600 kPa [MPa]", series="edge stress", y=g["stress_fs_mpa"]),
                 dict(value=v, metric="Max stress at 600 kPa [MPa]", series="300 MPa guideline", y=300.0),
                 dict(value=v, metric="Centre deflection w0/h at 600 kPa", series="w0/h", y=g["w0_over_h"]),
                 dict(value=v, metric="Centre deflection w0/h at 600 kPa", series="linear limit 0.5", y=0.5),
                 dict(value=v, metric="Resonance f1 [kHz]", series="clamped plate", y=g["f1_khz"]),
                 dict(value=v, metric="Force resolution [N]", series="noise-limited", y=g["detect_kpa"] * 1e3 * A)]
    return pd.DataFrame(rows)


def sw_fmech(values, design, sched, reps=4):
    rows = []
    s = sched
    # force the expulsion case so the dip is present
    s_exp = WeldSchedule(**{**s.__dict__, "current_kA": max(s.current_kA, 12.5)})
    for v, acq, b, pr, d in _acq_sweep(values, design, s_exp, reps, set_design=lambda d, v: d.copy(f_mech_hz=float(v))):
        F = acq["F_meas"]; Ft = acq["F_true"]
        tt = acq["t"]
        dips, tdips = [], []
        for j in range(F.shape[0]):
            te = pr.t_expulsion[j]
            if not np.isfinite(te):
                continue
            w = (tt >= te - 5e-3) & (tt < te + 40e-3)
            pre = np.median(F[j][(tt >= te - 6e-3) & (tt < te - 1e-3)])
            dips.append(100 * (pre - F[j][w].min()) / pre)
            pre_t = np.median(Ft[j][(tt >= te - 6e-3) & (tt < te - 1e-3)])
            tdips.append(100 * (pre_t - Ft[j][w].min()) / pre_t)
        noise_pct = 100 * np.nanstd(np.diff(F[:, (tt > 0.002) & (tt < 0.018)], axis=1)) / np.sqrt(2) / 3.0
        rows += [dict(value=v, metric="Expulsion force dip seen [%]", series="at the pressure sensor", y=float(np.mean(dips)) if dips else np.nan),
                 dict(value=v, metric="Expulsion force dip seen [%]", series="at the electrode (true)", y=float(np.mean(tdips)) if tdips else np.nan),
                 dict(value=v, metric="Dip / noise ratio", series="pressure channel", y=(float(np.mean(dips)) / noise_pct) if dips else np.nan)]
    return pd.DataFrame(rows)


def sw_lobe(values, design, sched, reps=1):
    rows = []
    for face in (6.0, 6.5, 7.0):
        b = WeldSchedule(**{**sched.__dict__, "face_mm": face}).to_batch(len(values))
        b["current_kA"] = np.asarray(values, float)
        pr = simulate_process(b)
        for j, v in enumerate(values):
            rows.append(dict(value=v, metric="Nugget diameter [mm]", series=f"face {face:.1f} mm", y=pr.nugget_mm[j]))
            rows.append(dict(value=v, metric="Expulsion (1 = yes)", series=f"face {face:.1f} mm", y=float(pr.expelled[j])))
        rows += [dict(value=v, metric="Nugget diameter [mm]", series="4 sqrt(t) limit", y=min_nugget(sched.sheet_mm)) for v in values]
    return pd.DataFrame(rows)


SWEEPS = {s.key: s for s in [
    Sweep("lobe", "Process: weld lobe vs current and electrode wear", "Set current", "kA", 6.0, 13.5, False, 9.0, sw_lobe,
          "Which current window gives a sound nugget, and how does a worn (larger) face move it?"),
    Sweep("turns", "Rogowski coil: number of turns N", "Turns N", "-", 100, 3000, True, 600, sw_turns,
          "More turns give more signal, but the output must stay inside the ADC range and the bandwidth must stay high.", integer=True),
    Sweep("leak", "Integrator: leak time constant and drift correction", "Leak time constant", "s", 0.01, 100.0, True, 0.0, sw_leak,
          "A leaky integrator bounds offset drift but droops on the (DC) MFDC current. Which correction removes the need for a leak?"),
    Sweep("loop", "Voltage taps: enclosed loop area (inductive pick-up)", "Loop area", "cm2", 0.0, 200.0, False, 50.0, sw_loop,
          "How badly does L di/dt corrupt each resistance estimator as the tap leads pick up more flux?"),
    Sweep("lambda", "Estimator: single-RLS forgetting factor", "lambda", "-", 0.90, 0.9995, False, 0.995, sw_lambda,
          "Short memory follows R but is noisy; long memory is smooth but lags. Is there a sweet spot?"),
    Sweep("lambdaL", "Estimator: slow inductance tracker (two-scale)", "lambda_L", "-", 0.99, 0.99999, False, 0.9998, sw_lambda_L,
          "How slow can the inductance tracker be before it stops following the gun?"),
    Sweep("fs", "Acquisition: sample rate", "Sample rate", "kHz", 5.0, 100.0, True, 20.0, sw_fs,
          "The ripple is at 2 kHz with harmonics above it. How fast must we sample?"),
    Sweep("bits", "Acquisition: ADC resolution", "ADC bits", "bit", 10, 18, False, 16, sw_bits,
          "Is quantisation a limit at the chosen ranges?", integer=True),
    Sweep("vnoise", "Voltage channel: EMI / amplifier noise", "Voltage noise", "mV rms", 0.5, 30.0, True, 3.0, sw_vnoise,
          "How robust is each estimator to the electrically noisy weld cell?"),
    Sweep("skew", "Synchronisation: voltage-vs-current time skew", "Skew", "us", 0.0, 50.0, False, 0.0, sw_skew,
          "A mismatch in the two channels' filters or sampling shifts v against i."),
    Sweep("diaphragm", "Force sensor: diaphragm thickness h (Milestone 1 sensor)", "Thickness h", "um", 15.0, 100.0, True, 40.0, sw_diaphragm,
          "Thin diaphragms are sensitive but overstressed and non-linear at 600 kPa (6 bar line)."),
    Sweep("fmech", "Force channel: arm / cylinder coupling bandwidth", "Coupling bandwidth", "Hz", 10.0, 1000.0, True, 60.0, sw_fmech,
          "Measuring force as cylinder pressure is cheap, but how much of the expulsion dip survives?"),
]}


def run_sweep(key, lo, hi, n, design: SensorDesign, sched: WeldSchedule, reps=6):
    sw = SWEEPS[key]
    vals = np.geomspace(lo, hi, n) if sw.log and lo > 0 else np.linspace(lo, hi, n)
    if sw.integer:
        vals = np.unique(np.round(vals))
    return sw.run(vals, design, sched, reps) if sw.run not in (sw_diaphragm, sw_lobe) else sw.run(vals, design, sched)
