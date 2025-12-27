from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray
    cols: list[str]

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def save(self, path: Path):
        np.savez(path, mean=self.mean, std=self.std, cols=np.array(self.cols, dtype=object))

    @staticmethod
    def load(path: Path) -> "Scaler":
        z = np.load(path, allow_pickle=True)
        return Scaler(mean=z["mean"], std=z["std"], cols=list(z["cols"].tolist()))


def add_time_features(df: pd.DataFrame, ts_col: str = "Tmstamp") -> pd.DataFrame:
    ts = pd.to_datetime(df[ts_col], errors="coerce")
    out = df.copy()
    # hour-of-day
    hour = ts.dt.hour + ts.dt.minute / 60.0
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    # day-of-week
    dow = ts.dt.dayofweek.astype(float)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    # day-of-year
    doy = ts.dt.dayofyear.astype(float)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 366.0)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 366.0)
    return out


def masked_mae_rmse(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> dict:
    """
    y_true/y_pred/mask: shape [N, H], mask is bool
    Returns overall + per-horizon
    """
    mask = mask.astype(bool)
    eps = 1e-12

    # overall (flatten valid points)
    valid = mask.reshape(-1)
    yt = y_true.reshape(-1)[valid]
    yp = y_pred.reshape(-1)[valid]
    if yt.size == 0:
        return {"mae": np.nan, "rmse": np.nan, "score": np.nan, "mae_h": [], "rmse_h": [], "score_h": []}

    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2) + eps))
    score = float((mae + rmse) / 2)

    # per horizon
    H = y_true.shape[1]
    mae_h, rmse_h, score_h = [], [], []
    for h in range(H):
        m = mask[:, h]
        if m.sum() == 0:
            mae_h.append(np.nan)
            rmse_h.append(np.nan)
            score_h.append(np.nan)
            continue
        yt_h = y_true[m, h]
        yp_h = y_pred[m, h]
        mae1 = float(np.mean(np.abs(yt_h - yp_h)))
        rmse1 = float(np.sqrt(np.mean((yt_h - yp_h) ** 2) + eps))
        mae_h.append(mae1)
        rmse_h.append(rmse1)
        score_h.append(float((mae1 + rmse1) / 2))

    return {"mae": mae, "rmse": rmse, "score": score, "mae_h": mae_h, "rmse_h": rmse_h, "score_h": score_h}


def make_segments_by_gap(ts: pd.Series, freq_minutes: int) -> np.ndarray:
    """Return segment id per row; new segment when time gap != freq."""
    t = pd.to_datetime(ts, errors="coerce")
    dt = t.diff().dt.total_seconds().fillna(freq_minutes * 60) / 60.0
    new_seg = (dt != freq_minutes).astype(int)
    seg_id = new_seg.cumsum().to_numpy()
    return seg_id


def build_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    valid_col: str,
    lookback_L: int,
    horizon_H: int,
    freq_minutes: int,
    strict_contiguous: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """
    Returns:
      X: [N, L, F]
      y: [N, H]
      mask: [N, H]  (future targets valid?)
      t0_index: timestamp of the "current time" t (last time in input window)
    """
    df = df.sort_values("Tmstamp").reset_index(drop=True)
    if strict_contiguous:
        seg = make_segments_by_gap(df["Tmstamp"], freq_minutes=freq_minutes)
    else:
        seg = np.zeros(len(df), dtype=int)

    X_list, y_list, m_list, t0_list = [], [], [], []

    feat = df[feature_cols].to_numpy(dtype=np.float32)
    tgt = df[target_col].to_numpy(dtype=np.float32)
    vld = df[valid_col].to_numpy(dtype=bool)
    ts = pd.to_datetime(df["Tmstamp"], errors="coerce")

    n = len(df)
    for i in range(lookback_L - 1, n - horizon_H):
        if strict_contiguous:
            # input window and future horizon must be in same segment
            if not (seg[i - lookback_L + 1] == seg[i] == seg[i + horizon_H]):
                continue

        x = feat[i - lookback_L + 1 : i + 1]  # L rows
        y = tgt[i + 1 : i + 1 + horizon_H]    # H rows (future)
        m = vld[i + 1 : i + 1 + horizon_H]    # per-horizon mask

        if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
            # 这里先保守：有 NaN 就丢窗口；后面想用 masked-feature 再升级
            continue

        X_list.append(x)
        y_list.append(y)
        m_list.append(m)
        t0_list.append(ts.iloc[i])

    if len(X_list) == 0:
        raise RuntimeError("No windows were created. Consider disabling strict_contiguous or check NaNs/frequency.")

    X = np.stack(X_list, axis=0)
    y = np.stack(y_list, axis=0)
    mask = np.stack(m_list, axis=0)
    t0_index = pd.DatetimeIndex(t0_list)
    return X, y, mask, t0_index


def fit_scaler_on_train(train_df: pd.DataFrame, feature_cols: list[str]) -> Scaler:
    x = train_df[feature_cols].to_numpy(dtype=np.float32)
    mean = np.nanmean(x, axis=0)
    std = np.nanstd(x, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return Scaler(mean=mean, std=std, cols=feature_cols)
