"""Elastic-inspired probabilistic anomaly scoring, normalization, and feature equalization.

Pure NumPy/SciPy module with zero CLI or UI dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import optimize, special, stats


_EPS = 1e-12
_LOG_005 = float(np.log(0.05))
_LOG_1E4 = float(np.log(1e-4))
_LOG_1E50 = float(np.log(1e-50))


def _as_1d_float(arr: np.ndarray | list[float]) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).ravel()
    return np.nan_to_num(out, nan=0.0, posinf=1e12, neginf=0.0)


def piecewise_raw_score(log_p: np.ndarray | float) -> np.ndarray | float:
    """Map log p-values to Elastic's 3-piecewise raw anomaly score in [0, 100].

    - p >= 0.05         -> 0.0
    - [1e-4, 0.05)      -> (0, 1]
    - [1e-50, 1e-4)     -> (1, 50]
    - < 1e-50           -> (50, 100]
    """
    is_scalar = np.ndim(log_p) == 0
    lp = np.asarray(log_p, dtype=np.float64)
    lp = np.minimum(lp, 0.0)

    raw = np.zeros_like(lp, dtype=np.float64)

    # Region 1: [1e-4, 0.05) -> (0, 1]
    m1 = (lp < _LOG_005) & (lp >= _LOG_1E4)
    if np.any(m1):
        raw[m1] = (_LOG_005 - lp[m1]) / (_LOG_005 - _LOG_1E4)

    # Region 2: [1e-50, 1e-4) -> (1, 50]
    m2 = (lp < _LOG_1E4) & (lp >= _LOG_1E50)
    if np.any(m2):
        raw[m2] = 1.0 + 49.0 * (_LOG_1E4 - lp[m2]) / (_LOG_1E4 - _LOG_1E50)

    # Region 3: < 1e-50 -> (50, 100]
    m3 = lp < _LOG_1E50
    if np.any(m3):
        # Smoothly approach 100 as log_p -> -inf (e.g. -500 -> ~100)
        excess = _LOG_1E50 - lp[m3]
        raw[m3] = 50.0 + 50.0 * (1.0 - np.exp(-excess / 100.0))

    raw = np.clip(raw, 0.0, 100.0)
    return float(raw.item()) if is_scalar else raw


class OneOfNScoreModel:
    """BIC-weighted mixture of Conjugate Log-Normal, Shifted Gamma, and 2-comp Log-GMM."""

    def __init__(self, eps: float = 1e-9, gmm_min_samples: int = 24) -> None:
        self.eps = float(eps)
        self.gmm_min_samples = int(gmm_min_samples)
        self.fitted: bool = False
        self.weights: dict[str, float] = {}
        self.lognorm_params: dict[str, float] = {}
        self.gamma_params: dict[str, float] = {}
        self.gmm_params: dict[str, Any] = {}
        self.n_val: int = 0

    def fit(self, val_errors: np.ndarray) -> "OneOfNScoreModel":
        x = np.maximum(_as_1d_float(val_errors), 0.0)
        n = int(len(x))
        if n == 0:
            raise ValueError("val_errors must be non-empty.")
        self.n_val = n

        y = np.log(x + self.eps)
        bics: dict[str, float] = {}

        # (a) Conjugate Log-Normal -> Student-t predictive on log(e + eps)
        mu = float(np.mean(y))
        var = float(np.var(y, ddof=1)) if n > 1 else 1e-4
        var = max(var, 1e-8)
        scale_t = float(np.sqrt(var * (1.0 + 1.0 / max(n, 1))))
        df_t = float(max(n - 1, 1))
        self.lognorm_params = {"mu": mu, "scale": scale_t, "df": df_t}
        ll_ln = float(np.sum(stats.t.logpdf(y, df=df_t, loc=mu, scale=scale_t)))
        bics["lognorm"] = -2.0 * ll_ln + 2.0 * np.log(max(n, 2))

        # (b) Shifted Gamma on x
        x_min = float(np.min(x))
        shift = x_min - 1e-6
        xs = np.maximum(x - shift, 1e-9)
        m_xs = float(np.mean(xs))
        v_xs = max(float(np.var(xs, ddof=1)) if n > 1 else 1e-6, 1e-10)
        k_shape = float(np.clip((m_xs ** 2) / v_xs, 0.1, 1000.0))
        theta_scale = float(max(v_xs / max(m_xs, 1e-9), 1e-9))
        self.gamma_params = {"shift": shift, "shape": k_shape, "scale": theta_scale}
        ll_gm = float(np.sum(stats.gamma.logpdf(xs, a=k_shape, scale=theta_scale)))
        bics["gamma"] = -2.0 * ll_gm + 3.0 * np.log(max(n, 2))

        # (c) 2-component Log-GMM (gated when n >= gmm_min_samples)
        if n >= self.gmm_min_samples:
            gmm = self._fit_2comp_gmm(y)
            self.gmm_params = gmm
            ll_gmm = float(np.sum(self._gmm_logpdf(y, gmm)))
            bics["gmm"] = -2.0 * ll_gmm + 5.0 * np.log(max(n, 2))
        else:
            self.gmm_params = {}

        # BIC weights via softmax(-0.5 * (BIC - min_BIC))
        keys = list(bics.keys())
        bic_vals = np.array([bics[k] for k in keys], dtype=np.float64)
        log_w = -0.5 * (bic_vals - np.min(bic_vals))
        w = np.exp(log_w - special.logsumexp(log_w))
        self.weights = {k: float(w_i) for k, w_i in zip(keys, w)}
        self.fitted = True
        return self

    @staticmethod
    def _fit_2comp_gmm(y: np.ndarray, max_iter: int = 25) -> dict[str, Any]:
        q25, q75 = np.percentile(y, [25.0, 75.0])
        means = np.array([q25, q75], dtype=np.float64)
        std_all = max(float(np.std(y)), 1e-3)
        stds = np.array([std_all * 0.7, std_all * 0.7], dtype=np.float64)
        pis = np.array([0.5, 0.5], dtype=np.float64)

        for _ in range(max_iter):
            lp0 = np.log(pis[0] + _EPS) + stats.norm.logpdf(y, loc=means[0], scale=stds[0])
            lp1 = np.log(pis[1] + _EPS) + stats.norm.logpdf(y, loc=means[1], scale=stds[1])
            denom = np.logaddexp(lp0, lp1)
            r0 = np.exp(lp0 - denom)
            r1 = 1.0 - r0
            n0 = max(float(np.sum(r0)), 1e-6)
            n1 = max(float(np.sum(r1)), 1e-6)
            pis = np.array([n0 / len(y), n1 / len(y)], dtype=np.float64)
            means = np.array([
                float(np.sum(r0 * y) / n0),
                float(np.sum(r1 * y) / n1),
            ])
            stds = np.array([
                max(float(np.sqrt(np.sum(r0 * (y - means[0]) ** 2) / n0)), 1e-3),
                max(float(np.sqrt(np.sum(r1 * (y - means[1]) ** 2) / n1)), 1e-3),
            ])

        return {
            "pis": pis.tolist(),
            "means": means.tolist(),
            "stds": stds.tolist(),
        }

    @staticmethod
    def _gmm_logpdf(y: np.ndarray, gmm: dict[str, Any]) -> np.ndarray:
        pis = gmm["pis"]
        means = gmm["means"]
        stds = gmm["stds"]
        lp0 = np.log(pis[0] + _EPS) + stats.norm.logpdf(y, loc=means[0], scale=stds[0])
        lp1 = np.log(pis[1] + _EPS) + stats.norm.logpdf(y, loc=means[1], scale=stds[1])
        return np.logaddexp(lp0, lp1)

    @staticmethod
    def _gmm_logsf(y: np.ndarray, gmm: dict[str, Any]) -> np.ndarray:
        pis = gmm["pis"]
        means = gmm["means"]
        stds = gmm["stds"]
        lsf0 = np.log(pis[0] + _EPS) + stats.norm.logsf(y, loc=means[0], scale=stds[0])
        lsf1 = np.log(pis[1] + _EPS) + stats.norm.logsf(y, loc=means[1], scale=stds[1])
        return np.minimum(np.logaddexp(lsf0, lsf1), 0.0)

    def log_pvalues(self, scores: np.ndarray | float) -> np.ndarray | float:
        if not self.fitted:
            raise RuntimeError("OneOfNScoreModel must be fitted before calling log_pvalues.")
        is_scalar = np.ndim(scores) == 0
        x = np.maximum(_as_1d_float(np.atleast_1d(scores)), 0.0)
        y = np.log(x + self.eps)

        terms: list[np.ndarray] = []
        if "lognorm" in self.weights:
            w = self.weights["lognorm"]
            p = self.lognorm_params
            lsf = stats.t.logsf(y, df=p["df"], loc=p["mu"], scale=p["scale"])
            terms.append(np.log(max(w, _EPS)) + lsf)

        if "gamma" in self.weights:
            w = self.weights["gamma"]
            gp = self.gamma_params
            xs = np.maximum(x - gp["shift"], 1e-9)
            lsf = stats.gamma.logsf(xs, a=gp["shape"], scale=gp["scale"])
            terms.append(np.log(max(w, _EPS)) + lsf)

        if "gmm" in self.weights and self.gmm_params:
            w = self.weights["gmm"]
            lsf = self._gmm_logsf(y, self.gmm_params)
            terms.append(np.log(max(w, _EPS)) + lsf)

        stacked = np.vstack(terms)
        log_p = np.minimum(special.logsumexp(stacked, axis=0), 0.0)
        return float(log_p[0]) if is_scalar else log_p

    def pvalues(self, scores: np.ndarray | float) -> np.ndarray | float:
        lp = self.log_pvalues(scores)
        return float(np.exp(lp)) if np.ndim(lp) == 0 else np.exp(lp)

    def threshold_for_alpha(self, alpha: float) -> float:
        if not self.fitted:
            raise RuntimeError("OneOfNScoreModel must be fitted before calling threshold_for_alpha.")
        alpha = float(np.clip(alpha, 1e-15, 0.999999))
        target_lp = float(np.log(alpha))

        lo = 0.0
        hi = max(float(np.exp(self.lognorm_params["mu"])), 1e-3)
        for _ in range(60):
            if float(self.log_pvalues(hi)) <= target_lp:
                break
            hi *= 2.0

        return float(optimize.brentq(lambda s: float(self.log_pvalues(s)) - target_lp, lo, hi, maxiter=100))

    def to_dict(self) -> dict[str, Any]:
        return {
            "eps": self.eps,
            "gmm_min_samples": self.gmm_min_samples,
            "fitted": self.fitted,
            "n_val": self.n_val,
            "weights": dict(self.weights),
            "lognorm_params": dict(self.lognorm_params),
            "gamma_params": dict(self.gamma_params),
            "gmm_params": dict(self.gmm_params),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OneOfNScoreModel":
        obj = cls(eps=float(data.get("eps", 1e-9)), gmm_min_samples=int(data.get("gmm_min_samples", 24)))
        obj.fitted = bool(data.get("fitted", False))
        obj.n_val = int(data.get("n_val", 0))
        obj.weights = {str(k): float(v) for k, v in data.get("weights", {}).items()}
        obj.lognorm_params = {str(k): float(v) for k, v in data.get("lognorm_params", {}).items()}
        obj.gamma_params = {str(k): float(v) for k, v in data.get("gamma_params", {}).items()}
        obj.gmm_params = dict(data.get("gmm_params", {}))
        return obj


class ScoreNormalizer:
    """Four-ceiling 0-100 normalizer supporting batch and online normalization."""

    def __init__(self, cold_start_k: float = 20.0) -> None:
        self.cold_start_k = float(cold_start_k)
        self.fitted: bool = False
        self.n_seen: int = 0
        self.hist_max: float = 1e-6
        self.knots_x: list[float] = []
        self.knots_y: list[float] = [0.0, 10.0, 25.0, 50.0, 75.0, 90.0]

    def fit(self, val_errors: np.ndarray) -> "ScoreNormalizer":
        x = np.maximum(_as_1d_float(val_errors), 0.0)
        if len(x) == 0:
            raise ValueError("val_errors must be non-empty.")
        self.n_seen = int(len(x))
        self.hist_max = max(float(np.max(x)), 1e-9)
        qs = np.percentile(x, [0.0, 50.0, 75.0, 90.0, 99.0, 100.0])
        # Ensure strictly non-decreasing knots
        self.knots_x = [float(v) for v in qs]
        self.fitted = True
        return self

    def update(self, score: float) -> None:
        s = max(float(score), 0.0)
        self.n_seen += 1
        if s > self.hist_max:
            self.hist_max = s

    def _quantile_map(self, x: np.ndarray) -> np.ndarray:
        if not self.knots_x:
            return np.zeros_like(x, dtype=np.float64)
        kx = np.asarray(self.knots_x, dtype=np.float64)
        ky = np.asarray(self.knots_y, dtype=np.float64)
        # Base piecewise linear interpolation up to hist_max
        out = np.interp(x, kx, ky)
        # >p90 / >hist_max tail resolution: smoothly map above hist_max toward 100
        p90 = kx[3]
        above = x > p90
        if np.any(above):
            scale = max(self.hist_max - p90, 1e-9)
            rel = (x[above] - p90) / scale
            out[above] = 50.0 + 50.0 * (1.0 - np.exp(-0.8 * rel))
        return np.clip(out, 0.0, 100.0)

    def normalize(
        self,
        scores: np.ndarray | float,
        log_p: np.ndarray | float | None = None,
    ) -> np.ndarray | float:
        if not self.fitted:
            raise RuntimeError("ScoreNormalizer must be fitted before calling normalize.")
        is_scalar = np.ndim(scores) == 0
        x = np.maximum(_as_1d_float(np.atleast_1d(scores)), 0.0)

        # Ceiling 2: piecewise quantile knot mapping with >p90 tail resolution
        q_score = self._quantile_map(x)

        # Ceiling 3: historical-max ratio ceiling: 100 * min(1.5*r, 0.5 + 0.5*r)
        r = x / max(self.hist_max, 1e-9)
        hist_ceil = 100.0 * np.minimum(1.5 * r, 0.5 + 0.5 * r)

        # Ceiling 4: sample-size / cold-start ceiling & absolute-probability ceiling
        sample_ceil = 100.0 * (1.0 - np.exp(-float(self.n_seen) / max(self.cold_start_k, 1.0)))

        out = np.minimum(q_score, hist_ceil)
        out = np.minimum(out, sample_ceil)

        if log_p is not None:
            lp = np.atleast_1d(np.asarray(log_p, dtype=np.float64))
            # Ceiling 1: noise floor ceiling (p >= 0.05 -> 0.0)
            abs_ceil = np.asarray(piecewise_raw_score(lp), dtype=np.float64)
            out = np.where(lp >= _LOG_005, 0.0, np.minimum(out, abs_ceil))

        out = np.clip(out, 0.0, 100.0)
        return float(out[0]) if is_scalar else out

    def normalize_one(self, score: float, log_p: float | None = None, update_state: bool = False) -> float:
        val = float(self.normalize(score, log_p=log_p))
        if update_state:
            self.update(score)
        return val

    def to_dict(self) -> dict[str, Any]:
        return {
            "cold_start_k": self.cold_start_k,
            "fitted": self.fitted,
            "n_seen": self.n_seen,
            "hist_max": self.hist_max,
            "knots_x": list(self.knots_x),
            "knots_y": list(self.knots_y),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScoreNormalizer":
        obj = cls(cold_start_k=float(data.get("cold_start_k", 20.0)))
        obj.fitted = bool(data.get("fitted", False))
        obj.n_seen = int(data.get("n_seen", 0))
        obj.hist_max = float(data.get("hist_max", 1e-6))
        obj.knots_x = [float(v) for v in data.get("knots_x", [])]
        obj.knots_y = [float(v) for v in data.get("knots_y", [0.0, 10.0, 25.0, 50.0, 75.0, 90.0])]
        return obj


def aggregate_two_signal(
    log_p_matrix: np.ndarray,
    joint_weight: float = 0.5,
    extreme_weight: float = 0.5,
    max_extreme: int = 3,
) -> np.ndarray:
    """Log-space Joint + Sidak-corrected M-of-N Extreme probability aggregation.

    Applies a p >= 0.05 significance gate (returns 0.0 log_p when gated).
    """
    lp = np.asarray(log_p_matrix, dtype=np.float64)
    if lp.ndim == 1:
        lp = lp[None, :]
    n_samples, n_features = lp.shape
    if n_features == 0:
        return np.zeros(n_samples, dtype=np.float64)

    lp = np.minimum(lp, 0.0)

    # 1. Joint signal: Fisher's combined log-p
    fisher_stat = -2.0 * np.sum(lp, axis=1)
    log_p_joint = np.minimum(stats.chi2.logsf(fisher_stat, df=2 * n_features), 0.0)

    # 2. Extreme signal: top-M smallest log-p with Sidak multiple-testing correction
    m = min(max(1, int(max_extreme)), n_features)
    sorted_lp = np.sort(lp, axis=1)[:, :m]
    # Sidak: p_sidak = 1 - (1 - p)^N; in log space: log(N) + log_p for small p, exact via log1p/expm1
    log1m_p = np.log1p(-np.exp(np.minimum(sorted_lp, -1e-15)))
    # 1 - (1 - p)^N = -expm1(N * log(1 - p))
    sidak_p = -np.expm1(n_features * log1m_p)
    log_p_sidak = np.log(np.clip(sidak_p, 1e-300, 1.0))
    # Combine top-M Sidak log-p values (Fisher on M)
    extreme_stat = -2.0 * np.sum(log_p_sidak, axis=1)
    log_p_extreme = np.minimum(stats.chi2.logsf(extreme_stat, df=2 * m), 0.0)

    w_sum = max(joint_weight + extreme_weight, _EPS)
    jw = joint_weight / w_sum
    ew = extreme_weight / w_sum
    combined = jw * log_p_joint + ew * log_p_extreme

    # Significance gate: p >= 0.05 -> 0.0 (log_p = 0.0)
    combined = np.where(combined >= _LOG_005, 0.0, combined)
    return combined


@dataclass
class FeatureEqualizer:
    """Per-feature log-error moment equalizer with CV floor."""

    cv_floor: float = 1e-4
    eps: float = 1e-9
    val_feat_log_mean: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    val_feat_log_std: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))

    def fit(self, val_sq_errors: np.ndarray) -> "FeatureEqualizer":
        err = np.maximum(np.asarray(val_sq_errors, dtype=np.float64), 0.0)
        if err.ndim == 1:
            err = err[:, None]
        log_err = np.log(err + self.eps)
        self.val_feat_log_mean = np.mean(log_err, axis=0)
        raw_std = np.std(log_err, axis=0, ddof=1) if err.shape[0] > 1 else np.ones(err.shape[1])
        floor = np.maximum(np.abs(self.val_feat_log_mean) * self.cv_floor, self.cv_floor)
        self.val_feat_log_std = np.maximum(raw_std, floor)
        return self

    def equalize(self, sq_errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.val_feat_log_mean.size == 0:
            raise RuntimeError("FeatureEqualizer must be fitted before calling equalize.")
        err = np.maximum(np.asarray(sq_errors, dtype=np.float64), 0.0)
        was_1d = err.ndim == 1
        if was_1d:
            err = err[None, :]
        log_err = np.log(err + self.eps)
        z = (log_err - self.val_feat_log_mean) / np.maximum(self.val_feat_log_std, self.cv_floor)
        pos_z = np.maximum(z, 0.0)
        row_sum = np.sum(pos_z, axis=1, keepdims=True)
        influence_pct = np.where(row_sum > _EPS, 100.0 * pos_z / np.maximum(row_sum, _EPS), 0.0)
        if was_1d:
            return z[0], influence_pct[0]
        return z, influence_pct

    def to_dict(self) -> dict[str, Any]:
        return {
            "cv_floor": self.cv_floor,
            "eps": self.eps,
            "val_feat_log_mean": self.val_feat_log_mean.tolist(),
            "val_feat_log_std": self.val_feat_log_std.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeatureEqualizer":
        obj = cls(cv_floor=float(data.get("cv_floor", 1e-4)), eps=float(data.get("eps", 1e-9)))
        obj.val_feat_log_mean = np.asarray(data.get("val_feat_log_mean", []), dtype=np.float64)
        obj.val_feat_log_std = np.asarray(data.get("val_feat_log_std", []), dtype=np.float64)
        return obj
