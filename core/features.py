"""Per-weld features extracted from the estimated dynamic-resistance curve and the force channel."""
from __future__ import annotations

import warnings

import numpy as np

from .sensors import block_mean

FEATURES = ["I_rms_kA", "R_init", "R_min", "t_min_ms", "R_beta", "t_beta_ms", "R_end",
            "post_drop", "post_slope", "max_drop_rate", "Q_J", "F_mean_kN", "F_dip_pct", "L_nH"]
FEATURE_INFO = {
    "I_rms_kA": "RMS secondary current over the weld (Rogowski channel)",
    "R_init": "mean R 3-6 ms after current start (contact condition) [uOhm]",
    "R_min": "minimum of the initial drop (contact breakdown) [uOhm]",
    "t_min_ms": "time of the initial minimum [ms]",
    "R_beta": "beta-peak value (melting starts) [uOhm]",
    "t_beta_ms": "time of the beta-peak [ms]",
    "R_end": "mean R over the last 10 ms of current [uOhm]",
    "post_drop": "R_beta - R_end, fall after the peak (nugget growth) [uOhm]",
    "post_slope": "post_drop / (t_end - t_beta) [uOhm/ms]",
    "max_drop_rate": "steepest 2-ms fall of R after the minimum (expulsion) [uOhm/ms]",
    "Q_J": "heat input Q = sum i^2 R dt [J]",
    "F_mean_kN": "mean electrode force during current (cylinder pressure) [kN]",
    "F_dip_pct": "largest force drop below its running maximum after melting [%]",
    "L_nH": "estimated tap-loop inductance [nH]",
}


def extract(acq: dict, b: dict, which="R_comp") -> np.ndarray:
    fs = acq["fs"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        R = block_mean(acq[which], fs) * 1e6               # uOhm, 1 ms blocks
        I = block_mean(np.where(acq["on"], acq["i_hat"], np.nan), fs)
        F = block_mean(acq["F_meas"], fs)
        B, m = R.shape
        tb = np.arange(m) + 0.5                            # ms
        t0 = b["pre_ms"]; tw = b["weld_ms"]
        rel = tb[None, :] - t0[:, None]                    # ms since current start
        win = (rel >= 2) & (rel < tw[:, None] - 1)
        Rw = np.where(win & np.isfinite(R), R, np.nan)

        out = np.full((B, len(FEATURES)), np.nan)
        for j in range(B):
            r = Rw[j]; x = rel[j]
            ok = np.isfinite(r)
            if ok.sum() < 20:
                continue
            init = np.nanmean(r[(x >= 3) & (x < 6)])
            early = (x >= 3) & (x < 40) & ok
            kmin = np.where(early)[0][np.nanargmin(r[early])]
            later = (np.arange(m) > kmin) & ok
            kb = np.where(later)[0][np.nanargmax(r[later])] if later.any() else kmin
            endm = (x >= tw[j] - 11) & (x < tw[j] - 1) & ok
            Rend = np.nanmean(r[endm])
            post = r[kb] - Rend
            slope = post / max(x[endm].mean() - x[kb], 1.0)
            d2 = r[2:] - r[:-2]
            d2 = np.where((np.arange(m - 2) > kmin) & np.isfinite(d2), d2, np.nan)
            mdr = -np.nanmin(d2) / 2.0 if np.isfinite(d2).any() else 0.0
            irms = np.sqrt(np.nanmean(I[j][(x >= 2) & (x < tw[j] - 1)] ** 2)) / 1e3
            Q = np.nansum((I[j] ** 2 * R[j] * 1e-6)[(x >= 0) & (x < tw[j])]) * 1e-3
            fw = F[j][(x >= 5) & (x < tw[j])]
            fmean = np.nanmean(fw)
            fl = F[j][(x >= x[kb]) & (x < tw[j] + 15)]
            run_max = np.maximum.accumulate(fl) if fl.size else np.array([fmean])
            fdip = 100 * np.nanmax((run_max - fl) / run_max) if fl.size else 0.0
            L = np.nanmedian(acq["L_slow"][j][acq["on"][j]]) * 1e9 if "L_slow" in acq else np.nan
            out[j] = [irms, init, r[kmin], x[kmin], r[kb], x[kb], Rend, post, slope, mdr, Q, fmean, fdip, L]
    return out
