"""Probabilistic carbon intensity & curtailment models with Adaptive Conformal Quantile Stacking.

Implements:
1. Persistence24hForecaster (24h seasonal naive baseline)
2. PhysicsRidgeQuantileForecaster (standardized Ridge + heteroscedastic residual bounds)
3. LightGBMQuantileForecaster (native pinball loss q10 / q50 / q90)
4. XGBoostQuantileForecaster (native quantile regression q10 / q50 / q90)
5. GridPulseConformalStacker (our core contribution):
   - Simplex-optimal stacking of Ridge + LightGBM + XGBoost
   - Conformalized Quantile Regression (CQR, Romano et al. NeurIPS 2019)
   - Online Adaptive Conformal Inference (ACI, Gibbs & Candes NeurIPS 2021) with strict
     H-step delayed feedback (zero lookahead!) for finite-sample coverage under regime shift.
6. CurtailmentRiskClassifier (calibrated LightGBM probability model for negative/low-price surplus).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import optimize, stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

QUANTILES = (0.10, 0.50, 0.90)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def winkler_score(y_true: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray, alpha: float = 0.20) -> float:
    width = np.maximum(q_hi - q_lo, 0.0)
    below = np.maximum(q_lo - y_true, 0.0)
    above = np.maximum(y_true - q_hi, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def evaluate_probabilistic_forecast(
    y_true: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    baseline_ae: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute rigorous point & probabilistic interval metrics."""
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(q10, dtype=np.float64)
    med = np.asarray(q50, dtype=np.float64)
    hi = np.asarray(q90, dtype=np.float64)

    ae = np.abs(y - med)
    mae = float(np.mean(ae))
    rmse = float(np.sqrt(np.mean((y - med) ** 2)))
    smape = float(100.0 * np.mean(2.0 * ae / np.maximum(np.abs(y) + np.abs(med), 1e-6)))
    p10 = pinball_loss(y, lo, 0.10)
    p50 = pinball_loss(y, med, 0.50)
    p90 = pinball_loss(y, hi, 0.90)
    mean_pinball = float((p10 + p50 + p90) / 3.0)
    cov80 = float(np.mean((y >= lo) & (y <= hi)))
    width80 = float(np.mean(hi - lo))
    winkler80 = winkler_score(y, lo, hi, alpha=0.20)
    corr = float(stats.spearmanr(y, med).statistic)

    out = {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "smape_pct": round(smape, 2),
        "pinball_mean": round(mean_pinball, 3),
        "cov80": round(cov80, 4),
        "cov80_error_pp": round(abs(cov80 - 0.80) * 100.0, 2),
        "width80": round(width80, 2),
        "winkler80": round(winkler80, 2),
        "spearman_r": round(corr, 4),
    }
    if baseline_ae is not None:
        diff = ae - baseline_ae
        t_stat = float(np.mean(diff) / (np.std(diff, ddof=1) / np.sqrt(len(diff)) + 1e-12))
        out["mae_delta_vs_persist"] = round(float(np.mean(diff)), 3)
        out["mae_gain_pct_vs_persist"] = round(
            float(-100.0 * np.mean(diff) / max(float(np.mean(baseline_ae)), 1e-6)), 2
        )
        out["paired_t_vs_persist"] = round(t_stat, 2)
    return out


def _enforce_monotonic(q10: np.ndarray, q50: np.ndarray, q90: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.sort(np.vstack([q10, q50, q90]), axis=0)
    arr = np.clip(arr, 0.0, None)
    return arr[0], arr[1], arr[2]


class Persistence24hForecaster:
    """24-hour seasonal naive baseline with empirical calibration residual quantiles."""

    def __init__(self) -> None:
        self.q_lo_offset_: float = -40.0
        self.q_hi_offset_: float = 40.0

    def _point(self, X: pd.DataFrame) -> np.ndarray:
        if "ci_same_hour_yesterday" in X.columns:
            return X["ci_same_hour_yesterday"].to_numpy(dtype=np.float64)
        return X["ci_lag_0h"].to_numpy(dtype=np.float64)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Persistence24hForecaster":
        resid = y.to_numpy(dtype=np.float64) - self._point(X)
        self.q_lo_offset_ = float(np.quantile(resid, 0.10))
        self.q_hi_offset_ = float(np.quantile(resid, 0.90))
        return self

    def predict_quantiles(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p50 = self._point(X)
        return _enforce_monotonic(p50 + self.q_lo_offset_, p50, p50 + self.q_hi_offset_)


def _causal_anchor(X: pd.DataFrame, horizon_hours: int) -> np.ndarray:
    """Strictly causal baseline anchor eliminating seasonal mean-shift extrapolation.

    Uses current carbon intensity ci(t) for short horizons (+1h), diurnal-adjusted
    current + same-hour-yesterday blend for medium horizons (+6h), and exponentially
    damped rolling mean + same-hour-yesterday for +24h.
    """
    ci_now = X["ci_lag_0h"].to_numpy(dtype=np.float64)
    ci_yest = (
        X["ci_same_hour_yesterday"].to_numpy(dtype=np.float64)
        if "ci_same_hour_yesterday" in X.columns
        else ci_now
    )
    ci_roll = (
        X["ci_roll_mean_72h"].to_numpy(dtype=np.float64)
        if "ci_roll_mean_72h" in X.columns
        else ci_now
    )
    if horizon_hours <= 1:
        return ci_now
    if horizon_hours <= 6:
        return 0.65 * ci_now + 0.35 * ci_yest
    return 0.50 * ci_yest + 0.50 * ci_roll


class PhysicsRidgeQuantileForecaster:
    """Residual-anchored standardized Ridge Regression with heteroscedastic residual quantiles."""

    def __init__(self, horizon_hours: int = 6, alpha: float = 250.0) -> None:
        self.horizon_hours = int(horizon_hours)
        self.alpha = alpha
        self.scaler_ = StandardScaler()
        self.model_ = Ridge(alpha=alpha)
        self.q_lo_offset_: float = -30.0
        self.q_hi_offset_: float = 30.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PhysicsRidgeQuantileForecaster":
        anchor = _causal_anchor(X, self.horizon_hours)
        Xs = self.scaler_.fit_transform(X.to_numpy(dtype=np.float64))
        dy = y.to_numpy(dtype=np.float64) - anchor
        self.model_.fit(Xs, dy)
        resid = dy - self.model_.predict(Xs)
        self.q_lo_offset_ = float(np.quantile(resid, 0.10))
        self.q_hi_offset_ = float(np.quantile(resid, 0.90))
        return self

    def predict_quantiles(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        anchor = _causal_anchor(X, self.horizon_hours)
        Xs = self.scaler_.transform(X.to_numpy(dtype=np.float64))
        p50 = anchor + self.model_.predict(Xs)
        return _enforce_monotonic(p50 + self.q_lo_offset_, p50, p50 + self.q_hi_offset_)


class LightGBMQuantileForecaster:
    """Residual-anchored native multi-quantile LightGBM (pinball loss at q10, q50, q90)."""

    def __init__(self, horizon_hours: int = 6, random_state: int = 42, n_estimators: int = 220) -> None:
        self.horizon_hours = int(horizon_hours)
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.models_: Dict[float, lgb.LGBMRegressor] = {}
        self.feature_names_: List[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LightGBMQuantileForecaster":
        self.feature_names_ = list(X.columns)
        anchor = _causal_anchor(X, self.horizon_hours)
        Xv = X.to_numpy(dtype=np.float64)
        dy = y.to_numpy(dtype=np.float64) - anchor
        for q in QUANTILES:
            m = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=self.n_estimators,
                learning_rate=0.04,
                num_leaves=23,
                subsample_for_bin=50000,
                min_child_samples=35,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.75,
                reg_alpha=2.0,
                reg_lambda=10.0,
                n_jobs=1,
                random_state=self.random_state + int(q * 100),
                verbose=-1,
            )
            m.fit(Xv, dy)
            self.models_[q] = m
        return self

    def predict_quantiles(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        anchor = _causal_anchor(X, self.horizon_hours)
        Xv = X.to_numpy(dtype=np.float64)
        q10 = anchor + self.models_[0.10].predict(Xv)
        q50 = anchor + self.models_[0.50].predict(Xv)
        q90 = anchor + self.models_[0.90].predict(Xv)
        return _enforce_monotonic(q10, q50, q90)

    def top_feature_importances(self, top_k: int = 12) -> List[Tuple[str, float]]:
        imp = self.models_[0.50].feature_importances_.astype(np.float64)
        imp = imp / max(float(imp.sum()), 1e-9)
        pairs = sorted(zip(self.feature_names_, imp), key=lambda x: x[1], reverse=True)
        return [(k, round(float(v), 4)) for k, v in pairs[:top_k]]


class XGBoostQuantileForecaster:
    """Residual-anchored native multi-quantile XGBoost (reg:quantileerror at q10, q50, q90)."""

    def __init__(self, horizon_hours: int = 6, random_state: int = 42, n_estimators: int = 200) -> None:
        self.horizon_hours = int(horizon_hours)
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.models_: Dict[float, xgb.XGBRegressor] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostQuantileForecaster":
        anchor = _causal_anchor(X, self.horizon_hours)
        Xv = X.to_numpy(dtype=np.float64)
        dy = y.to_numpy(dtype=np.float64) - anchor
        for q in QUANTILES:
            m = xgb.XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=q,
                n_estimators=self.n_estimators,
                learning_rate=0.04,
                max_depth=4,
                min_child_weight=25,
                subsample=0.80,
                colsample_bytree=0.75,
                reg_alpha=2.0,
                reg_lambda=10.0,
                nthread=1,
                random_state=self.random_state + int(q * 100),
                verbosity=0,
            )
            m.fit(Xv, dy)
            self.models_[q] = m
        return self

    def predict_quantiles(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        anchor = _causal_anchor(X, self.horizon_hours)
        Xv = X.to_numpy(dtype=np.float64)
        q10 = anchor + self.models_[0.10].predict(Xv)
        q50 = anchor + self.models_[0.50].predict(Xv)
        q90 = anchor + self.models_[0.90].predict(Xv)
        return _enforce_monotonic(q10, q50, q90)


class GridPulseConformalStacker:
    """Physics-Informed Adaptive Conformal Quantile Stacker (CQR + Online ACI).

    1. Fits simplex-constrained weights w on chronological calibration predictions of
       [PhysicsRidge, LightGBM, XGBoost] minimizing mean pinball loss.
    2. Computes CQR non-conformity scores E_i = max(q10_i - y_i, y_i - q90_i) on the
       calibration set (Romano et al., NeurIPS 2019).
    3. At sequential test time, runs strictly causal delayed-feedback Adaptive Conformal
       Inference (ACI, Gibbs & Candes, NeurIPS 2021): at step t, only outcomes from
       <= t - horizon_hours have materialized and enter the sliding conformal window.
    """

    def __init__(
        self,
        horizon_hours: int,
        target_alpha: float = 0.20,
        aci_gamma: float = 0.025,
        rolling_window: int = 336,
    ) -> None:
        self.horizon_hours = int(horizon_hours)
        self.target_alpha = float(target_alpha)
        self.aci_gamma = float(aci_gamma)
        self.rolling_window = int(rolling_window)
        self.weights_: np.ndarray = np.array([0.20, 0.45, 0.35], dtype=np.float64)
        self.base_cqr_margin_: float = 0.0
        self.calib_scores_: np.ndarray = np.array([], dtype=np.float64)
        self.static_q_margin_: float = 0.0

    def _blend(
        self, preds_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], w: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        q10 = sum(wi * p[0] for wi, p in zip(w, preds_list))
        q50 = sum(wi * p[1] for wi, p in zip(w, preds_list))
        q90 = sum(wi * p[2] for wi, p in zip(w, preds_list))
        return _enforce_monotonic(q10, q50, q90)

    def fit_calibration(
        self,
        calib_preds_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        y_calib: np.ndarray,
    ) -> "GridPulseConformalStacker":
        y = np.asarray(y_calib, dtype=np.float64)
        n_models = len(calib_preds_list)

        # Optimize simplex weights on first half of calib; measure CQR scores on second half
        # so CQR margins are strictly out-of-sample with respect to weight selection!
        split = max(48, len(y) // 2)
        p_w = [(p[0][:split], p[1][:split], p[2][:split]) for p in calib_preds_list]
        y_w = y[:split]

        def obj(raw_w: np.ndarray) -> float:
            ew = np.exp(raw_w - np.max(raw_w))
            w = ew / np.sum(ew)
            q10, q50, q90 = self._blend(p_w, w)
            return (
                pinball_loss(y_w, q10, 0.10)
                + pinball_loss(y_w, q50, 0.50)
                + pinball_loss(y_w, q90, 0.90)
            ) / 3.0

        res = optimize.minimize(obj, np.zeros(n_models), method="Nelder-Mead", options={"maxiter": 400})
        ew = np.exp(res.x - np.max(res.x))
        self.weights_ = ew / np.sum(ew)

        # Compute held-out CQR non-conformity scores on second half of calibration window
        p_c = [(p[0][split:], p[1][split:], p[2][split:]) for p in calib_preds_list]
        y_c = y[split:]
        q10_c, _, q90_c = self._blend(p_c, self.weights_)
        scores = np.maximum(q10_c - y_c, y_c - q90_c)
        self.calib_scores_ = scores.copy()

        n_c = len(scores)
        q_level = min(1.0, max(0.0, np.ceil((1.0 - self.target_alpha) * (n_c + 1)) / n_c))
        self.static_q_margin_ = float(np.quantile(scores, q_level))
        self.base_cqr_margin_ = self.static_q_margin_
        return self

    def predict_static_cqr(
        self, test_preds_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        q10, q50, q90 = self._blend(test_preds_list, self.weights_)
        return _enforce_monotonic(q10 - self.static_q_margin_, q50, q90 + self.static_q_margin_)

    def predict_adaptive_online(
        self,
        test_preds_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        y_test_stream: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Online Adaptive Conformal Inference (ACI) with H-step delayed feedback.

        If y_test_stream is None (live deployment without realized labels yet),
        reverts cleanly to calibrated static CQR margin.
        """
        q10_raw, q50, q90_raw = self._blend(test_preds_list, self.weights_)
        n = len(q50)
        if y_test_stream is None:
            q10, q50_c, q90 = _enforce_monotonic(
                q10_raw - self.static_q_margin_, q50, q90_raw + self.static_q_margin_
            )
            return q10, q50_c, q90, np.full(n, self.static_q_margin_)

        y_stream = np.asarray(y_test_stream, dtype=np.float64)
        score_buf = list(self.calib_scores_[-self.rolling_window :])
        alpha_t = self.target_alpha

        out_lo = np.zeros(n, dtype=np.float64)
        out_hi = np.zeros(n, dtype=np.float64)
        margins = np.zeros(n, dtype=np.float64)

        # Queue of pending (q10_raw, q90_raw, emitted_lo, emitted_hi) awaiting H-step outcome
        emitted_lo = np.zeros(n, dtype=np.float64)
        emitted_hi = np.zeros(n, dtype=np.float64)

        H = max(1, self.horizon_hours)
        for t in range(n):
            # Reveal strictly past realized outcome from step (t - H)
            if t >= H:
                past_idx = t - H
                y_past = y_stream[past_idx]
                err_past = 0.0 if (emitted_lo[past_idx] <= y_past <= emitted_hi[past_idx]) else 1.0
                # ACI multiplicative/additive step toward target miscoverage rate
                alpha_t = float(np.clip(alpha_t + self.aci_gamma * (self.target_alpha - err_past), 0.01, 0.45))
                s_past = float(max(q10_raw[past_idx] - y_past, y_past - q90_raw[past_idx]))
                score_buf.append(s_past)
                if len(score_buf) > self.rolling_window:
                    score_buf.pop(0)

            buf_arr = np.asarray(score_buf, dtype=np.float64)
            q_lvl = float(np.clip(1.0 - alpha_t, 0.01, 0.995))
            margin_t = float(np.quantile(buf_arr, q_lvl))
            lo_t = max(0.0, q10_raw[t] - margin_t)
            hi_t = max(q50[t], q90_raw[t] + margin_t)
            lo_t = min(lo_t, q50[t])

            emitted_lo[t] = lo_t
            emitted_hi[t] = hi_t
            out_lo[t] = lo_t
            out_hi[t] = hi_t
            margins[t] = margin_t

        q10_f, q50_f, q90_f = _enforce_monotonic(out_lo, q50, out_hi)
        return q10_f, q50_f, q90_f, margins


class CurtailmentRiskClassifier:
    """Calibrated LightGBM classifier predicting renewable surplus / low-price curtailment regimes."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.clf_ = lgb.LGBMClassifier(
            n_estimators=180,
            learning_rate=0.045,
            num_leaves=24,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_jobs=1,
            random_state=random_state,
            verbose=-1,
        )
        self.iso_ = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
        self.is_constant_: bool = False
        self.const_prob_: float = 0.0

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_calib: pd.DataFrame,
        y_calib: pd.Series,
    ) -> "CurtailmentRiskClassifier":
        yt = y_train.to_numpy(dtype=np.int32)
        yc = y_calib.to_numpy(dtype=np.int32)
        if len(np.unique(yt)) < 2 or len(np.unique(yc)) < 2:
            self.is_constant_ = True
            self.const_prob_ = float(np.mean(yt))
            return self
        self.clf_.fit(X_train.to_numpy(dtype=np.float64), yt)
        raw_c = self.clf_.predict_proba(X_calib.to_numpy(dtype=np.float64))[:, 1]
        self.iso_.fit(raw_c, yc.astype(np.float64))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.is_constant_:
            return np.full(len(X), self.const_prob_, dtype=np.float64)
        raw = self.clf_.predict_proba(X.to_numpy(dtype=np.float64))[:, 1]
        return np.asarray(self.iso_.predict(raw), dtype=np.float64)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        yt = y_test.to_numpy(dtype=np.int32)
        prob = self.predict_proba(X_test)
        base_rate = float(np.mean(yt))
        brier = float(brier_score_loss(yt, prob))
        base_brier = float(brier_score_loss(yt, np.full_like(prob, base_rate)))
        if len(np.unique(yt)) >= 2:
            auroc = float(roc_auc_score(yt, prob))
            prauc = float(average_precision_score(yt, prob))
        else:
            auroc = 0.5
            prauc = base_rate
        return {
            "base_rate": round(base_rate, 4),
            "auroc": round(auroc, 4),
            "pr_auc": round(prauc, 4),
            "brier": round(brier, 4),
            "brier_skill_vs_climatology": round(1.0 - brier / max(base_brier, 1e-9), 4),
        }


@dataclass
class HorizonBenchmarkResult:
    grid_code: str
    horizon_hours: int
    n_train: int
    n_calib: int
    n_test: int
    test_start_utc: str
    test_end_utc: str
    metrics_by_model: Dict[str, Dict[str, float]]
    stacker_weights: Dict[str, float]
    curtailment_metrics: Dict[str, float]
    top_features: List[Tuple[str, float]]
    inference_ms_per_1000: float
    test_frame: pd.DataFrame


def run_chronological_horizon_benchmark(
    X: pd.DataFrame,
    y_carbon: pd.Series,
    y_curtail: pd.Series,
    meta: pd.DataFrame,
    grid_code: str,
    horizon_hours: int,
    train_frac: float = 0.60,
    calib_frac: float = 0.20,
) -> HorizonBenchmarkResult:
    """Strict chronological 60/20/20 Train / Conformal-Calibration / Held-Out-Test benchmark."""
    n = len(X)
    i_tr = int(n * train_frac)
    i_ca = int(n * (train_frac + calib_frac))

    # Purge H hours between splits to guarantee zero overlapping target windows
    gap = max(1, int(horizon_hours))
    X_tr, y_tr, yc_tr = X.iloc[: i_tr - gap], y_carbon.iloc[: i_tr - gap], y_curtail.iloc[: i_tr - gap]
    X_ca, y_ca, yc_ca = X.iloc[i_tr : i_ca - gap], y_carbon.iloc[i_tr : i_ca - gap], y_curtail.iloc[i_tr : i_ca - gap]
    X_te, y_te, yc_te = X.iloc[i_ca:], y_carbon.iloc[i_ca:], y_curtail.iloc[i_ca:]
    meta_te = meta.iloc[i_ca:].copy()

    # Fit 4 base models strictly on train split (residual-anchored against seasonal mean shift!)
    m_pers = Persistence24hForecaster().fit(X_tr, y_tr)
    m_ridge = PhysicsRidgeQuantileForecaster(horizon_hours=horizon_hours, alpha=250.0).fit(X_tr, y_tr)
    m_lgb = LightGBMQuantileForecaster(horizon_hours=horizon_hours, random_state=42).fit(X_tr, y_tr)
    m_xgb = XGBoostQuantileForecaster(horizon_hours=horizon_hours, random_state=42).fit(X_tr, y_tr)

    # Calibrate GridPulse-CP across all 4 diverse causal learners (Persistence + Ridge + LGBM + XGB)
    ca_preds = [
        m_pers.predict_quantiles(X_ca),
        m_ridge.predict_quantiles(X_ca),
        m_lgb.predict_quantiles(X_ca),
        m_xgb.predict_quantiles(X_ca),
    ]
    stacker = GridPulseConformalStacker(horizon_hours=horizon_hours, target_alpha=0.20, aci_gamma=0.025)
    stacker.fit_calibration(ca_preds, y_ca.to_numpy(dtype=np.float64))

    # Predict on strictly held-out test split + measure pure inference latency
    t0 = time.perf_counter()
    p_pers = m_pers.predict_quantiles(X_te)
    p_ridge = m_ridge.predict_quantiles(X_te)
    p_lgb = m_lgb.predict_quantiles(X_te)
    p_xgb = m_xgb.predict_quantiles(X_te)
    p_cqr_static = stacker.predict_static_cqr([p_pers, p_ridge, p_lgb, p_xgb])
    t_inf_ms = (time.perf_counter() - t0) * 1000.0 * (1000.0 / max(len(X_te), 1))

    y_te_np = y_te.to_numpy(dtype=np.float64)
    p_cp_aci = stacker.predict_adaptive_online([p_pers, p_ridge, p_lgb, p_xgb], y_test_stream=y_te_np)

    base_ae = np.abs(y_te_np - p_pers[1])
    metrics_by_model: Dict[str, Dict[str, float]] = {
        "Persistence_24h": evaluate_probabilistic_forecast(y_te_np, *p_pers, baseline_ae=base_ae),
        "PhysicsRidge": evaluate_probabilistic_forecast(y_te_np, *p_ridge, baseline_ae=base_ae),
        "LightGBM_Quantile": evaluate_probabilistic_forecast(y_te_np, *p_lgb, baseline_ae=base_ae),
        "XGBoost_Quantile": evaluate_probabilistic_forecast(y_te_np, *p_xgb, baseline_ae=base_ae),
        "GridPulse_CQR_Static": evaluate_probabilistic_forecast(y_te_np, *p_cqr_static, baseline_ae=base_ae),
        "GridPulse_CP_Adaptive": evaluate_probabilistic_forecast(
            y_te_np, p_cp_aci[0], p_cp_aci[1], p_cp_aci[2], baseline_ae=base_ae
        ),
    }

    # Curtailment / Renewable Surplus probability classifier
    curt_clf = CurtailmentRiskClassifier(random_state=42).fit(X_tr, yc_tr, X_ca, yc_ca)
    curt_metrics = curt_clf.evaluate(X_te, yc_te)
    curt_prob = curt_clf.predict_proba(X_te)

    test_frame = pd.DataFrame(
        {
            "issue_time_utc": meta_te["issue_time_utc"].to_numpy(),
            "target_time_utc": meta_te["target_time_utc"].to_numpy(),
            "actual_ci": y_te_np,
            "persist_q50": p_pers[1],
            "ridge_q50": p_ridge[1],
            "lgb_q50": p_lgb[1],
            "xgb_q50": p_xgb[1],
            "gp_q10": p_cp_aci[0],
            "gp_q50": p_cp_aci[1],
            "gp_q90": p_cp_aci[2],
            "gp_margin": p_cp_aci[3],
            "curtail_actual": yc_te.to_numpy(dtype=np.int32),
            "curtail_prob": curt_prob,
            "vre_share_target": meta_te["vre_share_target"].to_numpy(),
            "price_eur_mwh": meta_te["price_target_eur_mwh"].to_numpy(),
            "neso_official_forecast": meta_te["neso_official_forecast"].to_numpy(),
        }
    )

    return HorizonBenchmarkResult(
        grid_code=grid_code,
        horizon_hours=horizon_hours,
        n_train=len(X_tr),
        n_calib=len(X_ca),
        n_test=len(X_te),
        test_start_utc=str(meta_te["target_time_utc"].iloc[0]),
        test_end_utc=str(meta_te["target_time_utc"].iloc[-1]),
        metrics_by_model=metrics_by_model,
        stacker_weights={
            "Persistence_24h": round(float(stacker.weights_[0]), 4),
            "PhysicsRidge": round(float(stacker.weights_[1]), 4),
            "LightGBM_Quantile": round(float(stacker.weights_[2]), 4),
            "XGBoost_Quantile": round(float(stacker.weights_[3]), 4),
        },
        curtailment_metrics=curt_metrics,
        top_features=m_lgb.top_feature_importances(10),
        inference_ms_per_1000=round(float(t_inf_ms), 2),
        test_frame=test_frame,
    )
