"""Production-run simulation and the drift-aware weld classifier (Milestone 4 validation).

A campaign is a sequence of welds on one gun:
  * electrode face grows (mushrooms) with every weld and is restored at each tip dressing,
    but not completely - a little growth is left after every dress;
  * a current stepper raises the set current with welds since dress (as plants do);
  * a new steel coil lot (different surface condition) arrives part-way through;
  * random process faults are injected: low current (shunting / cable fault -> undersized),
    high current or low force (-> expulsion).
Ground truth comes from the process model (nugget >= 4 sqrt(t), expulsion flag).

Three monitors are compared, all trained on the first part of the run and tested on the rest:
  A. fixed limits   - mean +/- k sigma of each feature on the first good welds (industry practice)
  B. absolute RF    - random forest on the absolute features
  C. drift-aware RF - random forest on absolute features + residuals against a rolling baseline
                      of recent welds the monitor itself accepted (causal, no labels needed online)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .features import FEATURES, extract
from .process import WeldSchedule, batch_from, simulate_process, label_welds, LABELS
from .sensors import SensorDesign, acquire

RESID_FEATURES = ["R_init", "R_min", "R_beta", "t_beta_ms", "R_end", "post_drop", "Q_J", "I_rms_kA", "F_mean_kN"]


@dataclass
class Campaign:
    n_welds: int = 1000
    dress_every: int = 200
    I0_kA: float = 9.0
    stepper_pct: float = 12.0        # current increase over one dress interval
    face0_mm: float = 6.0
    growth_mm_per_weld: float = 0.004
    residual_growth_mm: float = 0.09   # face growth left after each dressing
    lot_change_at: int = 600
    lot_surface: float = 1.4
    p_low_current: float = 0.07
    p_expulsion: float = 0.05
    p_shunt: float = 0.06
    noise_I_pct: float = 1.5
    noise_F_pct: float = 2.0
    surface_sigma: float = 0.10
    train_fraction: float = 0.4
    seed: int = 7


def build_schedule(c: Campaign):
    rng = np.random.default_rng(c.seed)
    n = np.arange(c.n_welds)
    cycle = n // c.dress_every
    since = n % c.dress_every
    face = c.face0_mm + c.residual_growth_mm * cycle + c.growth_mm_per_weld * since
    I = c.I0_kA * (1 + c.stepper_pct / 100 * since / c.dress_every)
    I = I * (1 + rng.normal(0, c.noise_I_pct / 100, c.n_welds))
    F = 3.0 * (1 + rng.normal(0, c.noise_F_pct / 100, c.n_welds))
    surf = np.exp(rng.normal(0, c.surface_sigma, c.n_welds)) * np.where(n >= c.lot_change_at, c.lot_surface, 1.0)
    fault = np.array(["none"] * c.n_welds, dtype=object)
    u = rng.random(c.n_welds)
    low = u < c.p_low_current
    hi = (u >= c.p_low_current) & (u < c.p_low_current + c.p_expulsion)
    sh = (u >= c.p_low_current + c.p_expulsion) & (u < c.p_low_current + c.p_expulsion + c.p_shunt)
    I = np.where(low, I * rng.uniform(0.74, 0.92, c.n_welds), I)
    shunt = np.where(sh, rng.uniform(0.10, 0.35, c.n_welds), 0.0)
    hi_cur = hi & (rng.random(c.n_welds) < 0.6)
    hi_frc = hi & ~hi_cur
    I = np.where(hi_cur, I * rng.uniform(1.25, 1.45, c.n_welds), I)
    F = np.where(hi_frc, F * rng.uniform(0.50, 0.65, c.n_welds), F)
    fault[sh] = "shunting"
    fault[low] = "low current"; fault[hi_cur] = "high current"; fault[hi_frc] = "low force"
    base = WeldSchedule()
    b = base.to_batch(c.n_welds)
    b["current_kA"] = I; b["force_kN"] = F; b["face_mm"] = face; b["surface"] = surf
    b["seed"] = n.astype(float) + 1000 * c.seed
    b["shunt"] = shunt
    meta = pd.DataFrame(dict(weld=n, cycle=cycle, since_dress=since, face_mm=face, I_set_kA=I,
                             force_kN=F, surface=surf, shunt=shunt, fault=fault))
    return b, meta


def run_campaign(c: Campaign, d: SensorDesign, progress=None):
    b, meta = build_schedule(c)
    rng = np.random.default_rng(c.seed + 1)
    feats, nug, lab, exp = [], [], [], []
    step = 100
    for s in range(0, c.n_welds, step):
        sl = slice(s, min(c.n_welds, s + step))
        bb = {k: v[sl] for k, v in b.items()}
        pr = simulate_process(bb)
        acq = acquire(bb, pr, d, rng)
        feats.append(extract(acq, bb, "R_comp" if d.estimator == "two-scale" else
                             {"RLS": "R_rls", "period mean": "R_avg", "point-wise": "R_pt"}[d.estimator]))
        nug.append(pr.nugget_mm); lab.append(label_welds(pr, bb["sheet_mm"])); exp.append(pr.expelled)
        if progress:
            progress(min(1.0, (s + step) / c.n_welds))
    df = meta.copy()
    df[FEATURES] = np.vstack(feats)
    df["nugget_mm"] = np.concatenate(nug)
    df["label"] = np.concatenate(lab)
    df["label_name"] = [LABELS[k] for k in df["label"]]
    return df


# ----------------------------------------------------------------------------
# Rolling baseline (causal)
# ----------------------------------------------------------------------------
class Baseline:
    """Median of the last K accepted welds; reset to the post-dress reference at every tip dress."""

    def __init__(self, K=25):
        self.K = K
        self.buf = []
        self.post_dress = []      # features of the first good welds after each dress
        self.ref0 = None

    def value(self):
        if self.buf:
            return np.median(np.array(self.buf[-self.K:]), axis=0)
        if self.post_dress:
            return np.median(np.array(self.post_dress), axis=0)
        return self.ref0

    def dress(self):
        self.buf = []

    def push(self, x, since):
        self.buf.append(x)
        if since < 15:
            self.post_dress.append(x)
        if self.ref0 is None:
            self.ref0 = x


def residual_table(df: pd.DataFrame, accept: np.ndarray, K=25):
    """Residuals against the causal baseline. accept[k] says whether weld k may enter the baseline
    (true labels during training, the monitor's own decision online)."""
    X = df[RESID_FEATURES].to_numpy()
    res = np.zeros_like(X); base = np.zeros_like(X)
    bl = Baseline(K)
    bl.ref0 = np.nanmedian(X[: min(30, len(X))], axis=0)
    for k in range(len(df)):
        if df["since_dress"].iat[k] == 0 and k > 0:
            bl.dress()
        ref = bl.value()
        base[k] = ref
        res[k] = X[k] - ref
        if accept[k] and np.all(np.isfinite(X[k])):
            bl.push(X[k], df["since_dress"].iat[k])
    return res, base


@dataclass
class EvalResult:
    name: str
    y_true: np.ndarray
    y_pred: np.ndarray

    def metrics(self):
        yt, yp = self.y_true, self.y_pred
        good = yt == 0
        und = yt == 1
        exp = yt == 2
        defect = yt > 0
        return dict(
            monitor=self.name,
            accuracy=float(np.mean(yt == yp)),
            false_alarm_rate=float(np.mean(yp[good] > 0)) if good.any() else np.nan,
            undersized_missed=float(np.mean(yp[und] == 0)) if und.any() else np.nan,
            expulsion_recall=float(np.mean(yp[exp] == 2)) if exp.any() else np.nan,
            defect_recall=float(np.mean(yp[defect] > 0)) if defect.any() else np.nan,
        )

    def confusion(self):
        m = np.zeros((3, 3), int)
        for a, p in zip(self.y_true, self.y_pred):
            m[a, p] += 1
        short = ["good", "under", "expel"]
        return pd.DataFrame(m, index=[f"true {l}" for l in short], columns=[f"→ {l}" for l in short])


ABS_FEATURES = [f for f in FEATURES if f not in ("t_min_ms", "L_nH")]


def evaluate(df: pd.DataFrame, train_fraction=0.4, seed=0, k_sigma=3.0):
    df = df.reset_index(drop=True).copy()
    X = df[ABS_FEATURES].to_numpy()
    X = np.where(np.isfinite(X), X, 0.0)
    y = df["label"].to_numpy()
    ntr = int(train_fraction * len(df))
    tr = np.arange(len(df)) < ntr
    te = ~tr
    out = {}

    # ---- A: fixed limits from the first good welds of the training period
    ref = df.iloc[:ntr][df["label"].iloc[:ntr] == 0].iloc[:150]
    cols = ["R_beta", "R_end", "Q_J", "post_drop", "max_drop_rate"]
    mu = ref[cols].mean(); sd = ref[cols].std()
    z = (df[cols] - mu) / sd
    out_lim = (z.abs() > k_sigma)
    pred_A = np.where(out_lim.any(axis=1), 1, 0)
    pred_A = np.where(z["max_drop_rate"] > k_sigma, 2, pred_A)
    out["A"] = EvalResult("A  fixed limits", y[te], pred_A[te])

    # ---- B: absolute random forest
    rf_b = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=seed)
    rf_b.fit(X[tr], y[tr])
    pred_B = rf_b.predict(X)
    out["B"] = EvalResult("B  absolute RF", y[te], pred_B[te])

    # ---- C: drift-aware random forest
    res_tr, _ = residual_table(df, accept=(y == 0))                # training: destructive-test labels
    XC = np.hstack([X, np.where(np.isfinite(res_tr), res_tr, 0.0)])
    rf_c = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=seed)
    rf_c.fit(XC[tr], y[tr])
    # online: sequential, the baseline is fed by the monitor's own "good" decisions
    pred_C = np.zeros(len(df), int)
    Xr = df[RESID_FEATURES].to_numpy()
    bl = Baseline(25)
    bl.ref0 = np.nanmedian(Xr[: min(30, len(Xr))], axis=0)
    base_hist = np.zeros_like(Xr)
    for k in range(len(df)):
        if df["since_dress"].iat[k] == 0 and k > 0:
            bl.dress()
        ref = bl.value(); base_hist[k] = ref
        r = np.where(np.isfinite(Xr[k] - ref), Xr[k] - ref, 0.0)
        if tr[k]:
            p = y[k]                                              # training period: labels known
        else:
            p = int(rf_c.predict(np.hstack([X[k], r])[None, :])[0])
        pred_C[k] = p
        if p == 0 and np.all(np.isfinite(Xr[k])):
            bl.push(Xr[k], df["since_dress"].iat[k])
    out["C"] = EvalResult("C  drift-aware RF", y[te], pred_C[te])

    df["pred_A"] = pred_A; df["pred_B"] = pred_B; df["pred_C"] = pred_C
    for j, f in enumerate(RESID_FEATURES):
        df[f"base_{f}"] = base_hist[:, j]
    # electrode health index: baseline R_end relative to its post-dress value (1.0 = fresh)
    post = df.groupby("cycle")["base_R_end"].transform(lambda s: s.iloc[3:15].median())
    df["health_index"] = df["base_R_end"] / post
    imp = pd.Series(rf_c.feature_importances_, index=ABS_FEATURES + [f"res_{f}" for f in RESID_FEATURES]).sort_values(ascending=False)
    return df, out, imp, ntr
