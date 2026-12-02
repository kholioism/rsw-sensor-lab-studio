"""Lumped, phenomenological model of one resistance spot weld (batched over B welds).

The model is deliberately simple. It is not a finite-element weld model; it reproduces the
*shape* of the dynamic-resistance curve that the literature describes, and how that shape
moves with current, force, electrode face diameter and surface condition:

  * contact breakdown  - interface resistance collapses as the asperities soften,
  * bulk heating       - resistivity of steel rises with temperature (beta-peak),
  * nugget growth      - after melting the contact / nugget area grows, so R falls,
  * expulsion          - when the nugget breaches the corona bond, R drops suddenly
                         and the electrodes set down (force dip).

State variables per weld:
  theta  normalised temperature of the sheet column under the electrode (0 = ambient, 1 = melting)
  dn     nugget diameter [mm]
  dc     electrode/sheet contact diameter [mm]

Everything is vectorised over the batch dimension so a production run of ~1000 welds,
or a parameter sweep, runs in about a second.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

# ----------------------------------------------------------------------------
# Material / model constants (mild or GA automotive steel, 2 x 1.0 mm stack)
# ----------------------------------------------------------------------------
RHO0 = 0.14e-6          # resistivity of steel at room temperature [Ohm m]
RHO_RATIO_MELT = 8.0    # rho(melting) / rho(room)  (~1.1-1.2 uOhm m near the solidus)
K_CONSTRICT = 1.25      # current-constriction factor of the sheet column
R_ELECTRODE = 12e-6     # Cu electrode caps + holders between the voltage taps [Ohm]
R_C0 = 55e-6            # initial interface (contact) resistance at 3 kN, 6 mm face [Ohm]
THETA_C = 0.10          # temperature scale of contact breakdown
F_REF = 3.0             # reference electrode force [kN]
D_REF = 6.0             # reference (new / dressed) face diameter [mm]

# heat balance  d(theta)/dt = KAPPA * i^2 * (R_bulk + 0.6 R_contact) / (A_c * 2t) - B_LOSS * theta
KAPPA = 0.60         # [ (1/s) / (W/mm^3) ]  lumped 1 / (rho c T_m) with an efficiency factor
B_LOSS = 22.0           # conduction loss to the water-cooled electrodes [1/s]
GROW = 1.5              # nugget growth constant  d(dn^2)/dt = GROW * excess heating   [mm^2 per unit]
CORONA = 0.9            # corona (solid-state ring) width the nugget can grow into [mm]
EXP_LIMIT = 0.95        # expulsion when dn > EXP_LIMIT * face * (F/F_REF)^0.6
R_EXP_DROP = 0.17       # fractional R drop at expulsion
F_EXP_DIP = 0.09        # fractional electrode-force dip at expulsion
INDENT = 0.22          # fractional stack-thickness reduction when dn = face diameter
F_THERM = 0.035         # force rise from thermal expansion of the nugget (fraction of F)


@dataclass
class WeldSchedule:
    """Process inputs for one weld (scalars) - the batch is built from arrays of these."""

    current_kA: float = 9.0        # set secondary current (mean)
    weld_ms: float = 200.0         # weld time
    force_kN: float = 3.0          # electrode force
    face_mm: float = 6.0           # electrode face diameter (grows with wear)
    surface: float = 1.0           # contact-resistance multiplier (coating / oil / scale)
    sheet_mm: float = 1.0          # thickness of each sheet (2-sheet stack)
    ripple_pp: float = 0.06        # MFDC current ripple, peak-to-peak / mean
    f_inverter: float = 1000.0     # inverter frequency [Hz]; ripple at 2 x f_inverter
    tau_rise_ms: float = 3.0       # current rise time constant
    shunt: float = 0.0             # fraction of the gun current bypassing through an adjacent weld
    wobble: float = 0.015          # rms of the constant-current regulator wobble (fraction of I)
    seed: float = 0                # seed for the wobble phases (one per weld)
    pre_ms: float = 20.0           # squeeze time recorded before current
    post_ms: float = 30.0          # hold time recorded after current

    def to_batch(self, n=1):
        return {k: np.full(n, float(v)) for k, v in asdict(self).items()}


def batch_from(schedules: list[WeldSchedule] | dict) -> dict:
    if isinstance(schedules, dict):
        return {k: np.asarray(v, dtype=float) for k, v in schedules.items()}
    keys = asdict(schedules[0]).keys()
    return {k: np.array([getattr(s, k) for s in schedules], dtype=float) for k in keys}


# ----------------------------------------------------------------------------
# Current waveform (analytic, any sample rate)
# ----------------------------------------------------------------------------
def _tri(phase):
    """Triangle wave in [-0.5, 0.5] with unit peak-to-peak, phase in cycles."""
    x = phase - np.floor(phase)
    return np.where(x < 0.5, 2 * x - 0.5, 1.5 - 2 * x)


def _on_phase(b, tr):
    """Current and di/dt while the current is on; tr = time since current start [s], shape [B, N]."""
    tau = b["tau_rise_ms"][:, None] * 1e-3
    I = b["current_kA"][:, None] * 1e3
    fr = 2.0 * b["f_inverter"][:, None]
    pp = b["ripple_pp"][:, None]
    tt = np.clip(tr, 0, None)
    env = I * (1 - np.exp(-tt / tau))
    denv = I / tau * np.exp(-tt / tau)
    ph = fr * tt
    tri = _tri(ph)
    dtri = np.where((ph - np.floor(ph)) < 0.5, 2.0, -2.0) * fr
    # non-periodic regulator wobble: sum of sinusoids 80-700 Hz with random phases (seeded per weld)
    w = np.zeros_like(env); dw = np.zeros_like(env)
    for j in range(b["seed"].shape[0]):
        rg = np.random.default_rng(int(b["seed"][j]) + 7919)
        f = rg.uniform(80, 700, 6); ph0 = rg.uniform(0, 2 * np.pi, 6); a = rg.normal(0, 1, 6)
        a = a / np.sqrt(np.sum(a ** 2) / 2) * b["wobble"][j]
        arg = 2 * np.pi * f[:, None] * tt[j][None, :] + ph0[:, None]
        w[j] = (a[:, None] * np.sin(arg)).sum(0)
        dw[j] = (a[:, None] * 2 * np.pi * f[:, None] * np.cos(arg)).sum(0)
    i = env * (1 + pp * tri + w)
    didt = denv * (1 + pp * tri + w) + env * (pp * dtri + dw)
    return i, didt


def current_waveform(b: dict, t: np.ndarray):
    """Secondary current i(t) [A] and di/dt [A/s] for every weld in the batch.

    t: 1-D time vector [s] measured from the start of the record (pre-weld window first).
    MFDC: an exponential rise to the set current, a triangular ripple at 2 x f_inverter plus a
    small non-periodic regulator wobble, and a continuous exponential fall after the weld time.
    """
    t0 = b["pre_ms"][:, None] * 1e-3
    tw = b["weld_ms"][:, None] * 1e-3
    tau_f = 2.0e-3
    tr = t[None, :] - t0
    on = (tr >= 0) & (tr < tw)
    off = tr >= tw
    i_on, di_on = _on_phase(b, tr)
    i_end, _ = _on_phase(b, tw - 1e-9)                 # current at the instant of turn-off
    i_off = i_end * np.exp(-np.clip(tr - tw, 0, None) / tau_f)
    i = np.where(on, i_on, np.where(off, i_off, 0.0))
    didt = np.where(on, di_on, np.where(off, -i_off / tau_f, 0.0))
    return i, didt


# ----------------------------------------------------------------------------
# Thermal-electrical process model
# ----------------------------------------------------------------------------
@dataclass
class ProcessResult:
    t: np.ndarray                 # [s] process-model time grid
    R: np.ndarray                 # [B, N] true resistance seen between the voltage taps, v/i_gun [Ohm]
    F: np.ndarray                 # [B, N] true electrode force [kN]
    theta: np.ndarray             # [B, N]
    dn: np.ndarray                # [B, N] nugget diameter [mm]
    dc: np.ndarray                # [B, N] contact diameter [mm]
    nugget_mm: np.ndarray         # [B] final nugget diameter
    expelled: np.ndarray          # [B] bool
    t_expulsion: np.ndarray       # [B] time of expulsion [s] (nan if none)
    t_melt: np.ndarray            # [B] time melting starts [s] (nan if never)
    meta: dict = field(default_factory=dict)


def simulate_process(b: dict, dt=2e-4) -> ProcessResult:
    B = len(b["current_kA"])
    T = (b["pre_ms"].max() + b["weld_ms"].max() + b["post_ms"].max()) * 1e-3
    t = np.arange(0.0, T, dt)
    N = len(t)
    i, _ = current_waveform(b, t)
    # heating uses the mean square of the ripple: <i^2> = env^2 (1 + pp^2/12)
    sh = b.get("shunt", np.zeros(B))
    i2 = (i * (1 - sh)[:, None]) ** 2  # current through the weld itself; the triangle is sampled at 5 kHz here; mean-square bias is negligible for pp <= 0.1

    tsh = b["sheet_mm"]                       # mm
    F = b["force_kN"]
    de = b["face_mm"]
    s = b["surface"]
    dc0 = de * (0.80 + 0.06 * np.clip(F / F_REF, 0.5, 1.6))       # initial contact diameter
    dc_max = np.minimum(1.35 * de, de + 2.0)
    exp_lim = EXP_LIMIT * de * (F / F_REF) ** 0.6
    rc0 = R_C0 * s * (F_REF / F) ** 0.7 * (D_REF / de) ** 2

    theta = np.zeros(B)
    dn = np.zeros(B)
    dc = dc0.copy()
    expelled = np.zeros(B, bool)
    t_exp = np.full(B, np.nan)
    t_melt = np.full(B, np.nan)
    collapse = np.zeros(B)                    # permanent R reduction after expulsion

    R_out = np.empty((B, N)); F_out = np.empty((B, N)); th_out = np.empty((B, N))
    dn_out = np.empty((B, N)); dc_out = np.empty((B, N))

    for k in range(N):
        A = np.pi / 4 * dc ** 2               # mm^2
        rho_ratio = np.where(theta < 1, 1 + (RHO_RATIO_MELT - 1) * np.clip(theta, 0, 1) ** 1.15, RHO_RATIO_MELT)
        t_eff = 2 * tsh * (1 - INDENT * np.clip(dn / de, 0, 1.2))      # electrode indentation shortens the path
        R_bulk = K_CONSTRICT * RHO0 * rho_ratio * (t_eff * 1e-3) / (A * 1e-6)
        R_cont = rc0 * np.exp(-theta / THETA_C) * (dc0 / dc) ** 2
        R = (R_bulk + R_cont + R_ELECTRODE) * (1 - collapse)

        heat = KAPPA * i2[:, k] * (R_bulk + 0.6 * R_cont) / (A * 2 * tsh)     # 1/s
        dtheta = heat - B_LOSS * theta
        # melting: temperature pinned at 1, excess heat grows the nugget
        melting = (theta >= 1.0) & (dtheta > 0)
        newly = melting & np.isnan(t_melt)
        t_melt[newly] = t[k]
        excess = np.where(melting, dtheta, 0.0)
        theta = np.where(melting, 1.0, np.clip(theta + dtheta * dt, 0, None))
        dn = np.sqrt(dn ** 2 + GROW * excess * dt * (dc0 / 5.0) ** 2)
        # contact area follows the nugget (plus the corona ring) once the sheets soften
        dc = np.clip(np.maximum(dc, np.maximum(dc0 + 0.6 * np.clip(theta, 0, 1) * (de - dc0) * 0.5, dn + CORONA)), None, dc_max)

        # expulsion
        ex = (~expelled) & (dn > exp_lim)
        if ex.any():
            expelled |= ex
            t_exp[ex] = t[k]
            collapse[ex] = R_EXP_DROP
            dn[ex] *= 0.97                    # some liquid metal is lost

        Fe = F * (1 + F_THERM * (dn / de))
        # set-down after expulsion: dip that recovers with ~8 ms time constant
        since = t[k] - np.nan_to_num(t_exp, nan=1e9)
        dip = np.where(expelled & (since >= 0), F_EXP_DIP * np.exp(-np.clip(since, 0, 1.0) / 8e-3), 0.0)
        Fe = Fe * (1 - dip)

        R_out[:, k] = R * (1 - sh); F_out[:, k] = Fe; th_out[:, k] = theta; dn_out[:, k] = dn; dc_out[:, k] = dc

    return ProcessResult(t=t, R=R_out, F=F_out, theta=th_out, dn=dn_out, dc=dc_out,
                         nugget_mm=dn.copy(), expelled=expelled, t_expulsion=t_exp, t_melt=t_melt,
                         meta=dict(dc0=dc0, exp_limit=exp_lim))


def min_nugget(sheet_mm):
    """Common acceptance criterion: nugget diameter >= 4 sqrt(t)."""
    return 4.0 * np.sqrt(sheet_mm)


def label_welds(pr: ProcessResult, sheet_mm) -> np.ndarray:
    """0 = good, 1 = undersized, 2 = expelled (expulsion takes priority)."""
    lab = np.where(pr.nugget_mm < min_nugget(sheet_mm), 1, 0)
    lab = np.where(pr.expelled, 2, lab)
    return lab


LABELS = ["good", "undersized", "expelled"]
