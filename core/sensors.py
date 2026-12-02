"""Sensor chain models and the signal-processing used by the monitor.

Channels
  1. Current  - Rogowski coil (air-cored toroid) -> coil bandwidth -> anti-alias filter -> ADC
                -> digital integration with pre-weld offset nulling (and optional leak).
  2. Voltage  - differential taps on the electrode holders. The tap leads enclose part of the
                secondary loop, so the measured voltage is  v = R i + L_eff di/dt.
  3. Force    - piezoresistive silicon pressure sensor (the Milestone-1 design) on the gun's
                pneumatic cylinder: p = F / A_cyl. The electrode force reaches the cylinder
                through the arm/piston compliance, modelled as a 2nd-order low-pass.

Estimators of dynamic resistance
  * point-wise   R = v / i                         (no inductive correction)
  * period mean  R = sum(v) / sum(i) per ripple period (1 / 2 f_inv)
  * RLS          [R, L] from  v = R i + L di/dt  with forgetting factor lambda; the regressor
                 di/dt is the Rogowski coil output itself (before integration).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import signal

from .process import current_waveform, ProcessResult

MU0 = 4e-7 * np.pi
KB = 1.380649e-23


# ----------------------------------------------------------------------------
# Piezoresistive diaphragm (same equations as the course Sensor Lab Studio,
# p-type <110> Si, Kanda doping trend at 1e18 cm^-3, full bridge)
# ----------------------------------------------------------------------------
SI_E, SI_NU, SI_RHO = 169e9, 0.28, 2330.0
SI_PI0 = 71.8e-11


def si_gauge_factor(doping=1e18):
    P = float(np.interp(np.log10(np.clip(doping, 1e17, 1e20)), [17, 18, 19, 20], [1.0, 0.85, 0.40, 0.14]))
    return 1.0 + 2.0 * SI_NU + SI_PI0 * P * SI_E


def diaphragm(a_um, h_um, vs, p_fs_kpa, doping=1e18, r0_kohm=5.0, e_amp_nv=300.0, bw_hz=2000.0, fc_hz=100.0):
    """Static design figures of the square clamped diaphragm (full Wheatstone bridge)."""
    a, h = np.asarray(a_um) * 1e-6, np.asarray(h_um) * 1e-6
    gf = si_gauge_factor(doping)
    s_per_pa = vs * gf * 0.3078 * (a / h) ** 2 * (1 - SI_NU ** 2) / SI_E           # V/Pa
    sens_mv_kpa = s_per_pa * 1e3 * 1e3
    sigma_fs = 0.3078 * p_fs_kpa * 1e3 * (a / h) ** 2                               # Pa
    D = SI_E * h ** 3 / (12 * (1 - SI_NU ** 2))
    w0 = 0.00126 * p_fs_kpa * 1e3 * a ** 4 / D
    f1 = 35.99 / (2 * np.pi * a ** 2) * np.sqrt(D / (SI_RHO * h))
    ej2 = 4 * KB * 298.15 * r0_kohm * 1e3
    ea2 = (e_amp_nv * 1e-9) ** 2
    eq_bw = bw_hz + fc_hz * np.log(max(bw_hz / 0.1, 1.0))
    noise_v = np.sqrt((ej2 + ea2) * eq_bw)
    return dict(sens_mv_per_kpa=sens_mv_kpa, fso_mv=sens_mv_kpa * p_fs_kpa,
                stress_fs_mpa=sigma_fs / 1e6, w0_over_h=w0 / h, f1_khz=f1 / 1e3,
                noise_mv=noise_v * 1e3, detect_kpa=noise_v * 1e3 / sens_mv_kpa, gauge_factor=gf)


# ----------------------------------------------------------------------------
# Rogowski coil
# ----------------------------------------------------------------------------
def rogowski(N, r_in_mm, r_out_mm, h_mm, r_term_ohm=100.0, r_wire_ohm=8.0):
    """Mutual inductance, self inductance and bandwidth of a rectangular-section toroid."""
    g = h_mm * 1e-3 * np.log(r_out_mm / r_in_mm) / (2 * np.pi)
    M = MU0 * N * g
    Lc = MU0 * N ** 2 * g
    f_bw = (r_term_ohm + r_wire_ohm) / (2 * np.pi * Lc)
    return dict(M=M, Lc=Lc, f_bw=f_bw, sens_mV_per_kA_per_ms=M * 1e9)


# ----------------------------------------------------------------------------
# Design dataclass
# ----------------------------------------------------------------------------
@dataclass
class SensorDesign:
    # Rogowski coil
    coil_N: float = 600
    coil_r_in_mm: float = 40.0
    coil_r_out_mm: float = 50.0
    coil_h_mm: float = 12.0
    coil_r_term: float = 1000.0
    coil_noise_mv: float = 2.0          # rms noise at the ADC input (EMI + amplifier)
    integ_leak_s: float = 0.0           # 0 = ideal integrator (no leak); else leak time constant
    offset_null: bool = True            # estimate offset in the pre-weld window and subtract
    zero_end: bool = True               # current must be zero again after the weld: remove residual ramp
    coil_offset_mv: float = 0.5         # uncalibrated amplifier offset
    # voltage channel
    tap_loop_cm2: float = 50.0          # area enclosed between tap leads and secondary loop
    l_per_cm2_nh: float = 2.0           # coupling  L_eff = l_per_cm2 * area
    v_noise_mv: float = 3.0             # rms noise at the ADC input
    skew_us: float = 0.0                # time skew of voltage vs current channel
    # acquisition
    fs_khz: float = 20.0                # ADC sample rate
    adc_bits: float = 16
    v_range: float = 2.5                # ADC input range +/- [V] (both channels)
    aa_ratio: float = 0.4               # anti-alias cut-off as a fraction of fs
    # estimator
    rls_lambda: float = 0.995           # single-time-scale RLS (R and L together)
    rls_lambda_L: float = 0.9998        # slow inductance tracker of the two-time-scale estimator
    estimator: str = "two-scale"        # which R estimate the monitor uses
    # force channel
    cyl_bore_mm: float = 125.0
    pr_a_um: float = 1000.0
    pr_h_um: float = 40.0
    pr_vs: float = 5.0
    pr_doping: float = 5.2e18           # reproduces the Milestone-1 sensitivity of 0.342 mV/kPa
    pr_noise_mv: float = 0.05
    f_mech_hz: float = 60.0             # arm / cylinder coupling bandwidth
    # simulation
    fs_sim_khz: float = 200.0

    def copy(self, **kw):
        d = asdict(self); d.update(kw); return SensorDesign(**d)


def _adc(x, bits, vr):
    q = 2 * vr / 2 ** bits
    return np.clip(np.round(x / q) * q, -vr, vr)


def _lp1(x, fc, fs):
    if fc >= 0.45 * fs:
        return x
    b, a = signal.butter(1, fc / (fs / 2))
    return signal.lfilter(b, a, x, axis=-1)


def _lp2(x, fc, fs):
    b, a = signal.butter(2, min(fc / (fs / 2), 0.99))
    return signal.lfilter(b, a, x, axis=-1)


def _aa(x, fc, fs):
    b, a = signal.butter(4, min(fc / (fs / 2), 0.99))
    return signal.lfilter(b, a, x, axis=-1)


# ----------------------------------------------------------------------------
# RLS (vectorised over the batch)
# ----------------------------------------------------------------------------
def rls_RL(v, i, didt, lam, gate):
    """Forgetting-factor RLS for v = R i + L di/dt. Returns R_hat, L_hat [B, N]."""
    B, N = v.shape
    # scale regressors to O(1) for conditioning:  x1 = i/1e4, x2 = didt/1e7
    s1, s2 = 1e4, 1e7
    th1 = np.zeros(B); th2 = np.zeros(B)
    p11 = np.full(B, 1e2); p12 = np.zeros(B); p22 = np.full(B, 1e2)
    R = np.full((B, N), np.nan); L = np.full((B, N), np.nan)
    for k in range(N):
        g = gate[:, k]
        x1 = i[:, k] / s1; x2 = didt[:, k] / s2; y = v[:, k]
        Px1 = p11 * x1 + p12 * x2
        Px2 = p12 * x1 + p22 * x2
        den = lam + x1 * Px1 + x2 * Px2
        k1 = Px1 / den; k2 = Px2 / den
        e = y - (th1 * x1 + th2 * x2)
        th1 = np.where(g, th1 + k1 * e, th1)
        th2 = np.where(g, th2 + k2 * e, th2)
        n11 = (p11 - k1 * Px1) / lam
        n12 = (p12 - k1 * Px2) / lam
        n22 = (p22 - k2 * Px2) / lam
        p11 = np.where(g, n11, p11); p12 = np.where(g, n12, p12); p22 = np.where(g, n22, p22)
        R[:, k] = th1 / s1; L[:, k] = th2 / s2
    return R, L


# ----------------------------------------------------------------------------
# Full acquisition + estimation for a batch of welds
# ----------------------------------------------------------------------------
def acquire(b: dict, pr: ProcessResult, d: SensorDesign, rng=None, chunk=64):
    rng = np.random.default_rng() if rng is None else rng
    B = len(b["current_kA"])
    out = []
    for s in range(0, B, chunk):
        sl = slice(s, min(B, s + chunk))
        bb = {k: v[sl] for k, v in b.items()}
        out.append(_acquire_chunk(bb, pr, sl, d, rng))
    res = {}
    for k in out[0]:
        if isinstance(out[0][k], np.ndarray) and out[0][k].ndim >= 1 and out[0][k].shape[0] == min(chunk, B) and k != "t":
            res[k] = np.concatenate([o[k] for o in out], axis=0)
        else:
            res[k] = out[0][k]
    return res


def _acquire_chunk(b, pr, sl, d, rng):
    fs_sim = d.fs_sim_khz * 1e3
    fs = d.fs_khz * 1e3
    dec = max(1, int(round(fs_sim / fs)))
    fs = fs_sim / dec
    T = pr.t[-1] + (pr.t[1] - pr.t[0])
    t = np.arange(0, T, 1 / fs_sim)
    Bc = len(b["current_kA"])

    i, didt = current_waveform(b, t)
    Rt = np.vstack([np.interp(t, pr.t, r) for r in pr.R[sl]])
    Ft = np.vstack([np.interp(t, pr.t, f) for f in pr.F[sl]])

    ts = t[::dec]
    # ---- current channel
    coil = rogowski(d.coil_N, d.coil_r_in_mm, d.coil_r_out_mm, d.coil_h_mm, d.coil_r_term)
    M = coil["M"]
    e = M * didt
    e = _lp1(e, coil["f_bw"], fs_sim)
    e = _aa(e, d.aa_ratio * fs, fs_sim)
    e_s = e[:, ::dec]
    e_s = e_s + d.coil_offset_mv * 1e-3 + rng.normal(0, d.coil_noise_mv * 1e-3, e_s.shape)
    e_s = _adc(e_s, d.adc_bits, d.v_range)

    # ---- voltage channel
    L_eff = d.l_per_cm2_nh * 1e-9 * d.tap_loop_cm2
    v = Rt * i + L_eff * didt
    if d.skew_us:
        v = np.roll(v, int(round(d.skew_us * 1e-6 * fs_sim)), axis=1)
    v = _aa(v, d.aa_ratio * fs, fs_sim)
    v_s = v[:, ::dec] + rng.normal(0, d.v_noise_mv * 1e-3, (Bc, e_s.shape[1]))
    v_s = _adc(v_s, d.adc_bits, d.v_range)

    pre = ts < (b["pre_ms"][:, None] * 1e-3 - 2e-3)

    # ---- digital integration of the coil
    off = np.where(d.offset_null, np.nanmean(np.where(pre, e_s, np.nan), axis=1), 0.0)[:, None]
    didt_hat = (e_s - off) / M
    if d.integ_leak_s and d.integ_leak_s > 0:
        a = np.exp(-1 / (fs * d.integ_leak_s))
        i_hat = signal.lfilter([1 / fs], [1, -a], didt_hat, axis=1)
    else:
        i_hat = np.cumsum(didt_hat, axis=1) / fs
    if d.zero_end:
        # two-point zero: the integral must be zero before and after the weld, so a residual at the
        # end of the hold window is integrator drift -> remove it as a linear ramp from current start
        t_on = b["pre_ms"][:, None] * 1e-3
        t_off = (b["pre_ms"] + b["weld_ms"] + 15.0)[:, None] * 1e-3
        tail = ts[None, :] >= t_off
        resid = np.nanmean(np.where(tail, i_hat, np.nan), axis=1)[:, None]
        t_tail = np.nanmean(np.where(tail, ts[None, :], np.nan), axis=1)[:, None]
        ramp = np.clip((ts[None, :] - t_on) / (t_tail - t_on), 0, None)
        i_hat = i_hat - resid * ramp

    # ---- force channel (piezoresistive pressure sensor on the cylinder)
    A_cyl = np.pi / 4 * (d.cyl_bore_mm * 1e-3) ** 2
    F0 = Ft[:, :1]
    F_cyl = (_lp2(Ft - F0, d.f_mech_hz, fs_sim) + F0)[:, ::dec]
    p_kpa = F_cyl * 1e3 / A_cyl / 1e3
    dg = diaphragm(d.pr_a_um, d.pr_h_um, d.pr_vs, 600.0, doping=d.pr_doping)
    vf = dg["sens_mv_per_kpa"] * p_kpa + rng.normal(0, d.pr_noise_mv, p_kpa.shape)
    F_meas = vf / dg["sens_mv_per_kpa"] * 1e3 * A_cyl / 1e3          # kN

    # ---- true reference values at the ADC instants
    i_true = i[:, ::dec]; R_true = Rt[:, ::dec]; didt_true = didt[:, ::dec]

    # ---- resistance estimators
    on = (ts[None, :] >= b["pre_ms"][:, None] * 1e-3) & (ts[None, :] < (b["pre_ms"] + b["weld_ms"])[:, None] * 1e-3)
    gate = on & (i_hat > 0.25 * b["current_kA"][:, None] * 1e3)
    with np.errstate(divide="ignore", invalid="ignore"):
        R_pt = np.where(gate, v_s / i_hat, np.nan)
    R_rls, L_rls = rls_RL(v_s, i_hat, didt_hat, d.rls_lambda, gate)
    R_rls = np.where(gate, R_rls, np.nan)
    # period mean (ripple period = 1 / (2 f_inv)), computed on the ADC grid
    per = max(1, int(round(fs / (2 * b["f_inverter"][0]))))
    R_avg = _block_ratio(v_s, i_hat, gate, per)
    # two-time-scale estimator: L tracked slowly (it is a property of the gun),
    # R from the inductance-compensated voltage, averaged over one ripple period
    _, L_slow = rls_RL(v_s, i_hat, didt_hat, d.rls_lambda_L, gate)
    v_comp = v_s - L_slow * didt_hat
    R_comp = _block_ratio(v_comp, i_hat, gate, per)

    return dict(t=ts, fs=fs, i_hat=i_hat, didt_hat=didt_hat, v=v_s, e=e_s, i_true=i_true, didt_true=didt_true,
                R_true=R_true, R_pt=R_pt, R_rls=R_rls, L_rls=L_rls, R_avg=R_avg, R_comp=R_comp, L_slow=L_slow,
                F_meas=F_meas, F_true=Ft[:, ::dec], p_kpa=p_kpa, gate=gate, on=on,
                L_eff=np.full(Bc, L_eff), M=np.full(Bc, M), coil_fbw=np.full(Bc, coil["f_bw"]))


def _block_ratio(v, i, gate, n):
    B, N = v.shape
    m = N // n
    vv = np.where(gate, v, np.nan)[:, : m * n].reshape(B, m, n)
    ii = np.where(gate, i, np.nan)[:, : m * n].reshape(B, m, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.nansum(vv, axis=2) / np.nansum(ii, axis=2)
        full = np.all(np.isfinite(vv), axis=2)
    r = np.where(full, r, np.nan)
    out = np.repeat(r, n, axis=1)
    if out.shape[1] < N:
        out = np.hstack([out, np.full((B, N - out.shape[1]), np.nan)])
    return out


def block_mean(x, fs, ms=1.0):
    n = max(1, int(round(fs * ms * 1e-3)))
    B, N = x.shape
    m = N // n
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(x[:, : m * n].reshape(B, m, n), axis=2)
