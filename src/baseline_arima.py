import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm

from statsmodels.tsa.arima.model import ARIMA

from farm_dataset import masked_mae_rmse


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def load_cfg(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = ap.parse_args()

    cfg = load_cfg(Path(args.config))

    proc_dir = Path(cfg.get("output", {}).get("dir", "outputs/processed"))
    dataset_dir = Path(cfg.get("output", {}).get("dataset_dir", "outputs/datasets"))
    run_dir = Path(cfg.get("output", {}).get("run_dir", "outputs/runs")) / "arima"
    ensure_dir(run_dir)

    order = tuple(cfg.get("arima", {}).get("order", [2, 0, 2]))
    trend = cfg.get("arima", {}).get("trend", "n")
    max_samples = int(cfg.get("arima", {}).get("max_samples", 2000))

    lookback_L = int(cfg["time"]["lookback_L"])
    horizon_H = int(cfg["time"]["horizon_H"])

    # 读窗口 (y/mask/t0)
    z = np.load(dataset_dir / f"farm_{args.split}.npz", allow_pickle=True)
    y = z["y"].astype(np.float32)        # [N,H]
    mask = z["mask"].astype(bool)
    t0 = pd.to_datetime(z["t0"])         # [N]

    # 读 split 序列并建索引：用于取历史窗口
    df = pd.read_parquet(proc_dir / f"farm_{args.split}.parquet")
    df["Tmstamp"] = pd.to_datetime(df["Tmstamp"], errors="coerce")
    df = df.sort_values("Tmstamp").reset_index(drop=True)

    # 用 position 方式拿窗口（更快更稳）
    pos_map = pd.Series(np.arange(len(df)), index=df["Tmstamp"])
    pos = pos_map.reindex(t0).to_numpy()
    ok_pos = np.isfinite(pos)
    pos = pos.astype(int, copy=False)

    # 选择样本（先抽样跑通）
    N = y.shape[0]
    idx = np.arange(N)
    if max_samples > 0 and N > max_samples:
        idx = np.linspace(0, N - 1, max_samples).round().astype(int)

    yhat = np.full_like(y, np.nan, dtype=np.float32)
    used = 0

    for j in tqdm(idx, desc="ARIMA rolling", unit="sample"):
        if not ok_pos[j]:
            continue
        p = pos[j]
        # t0 对应 df[p]，历史窗口是 [p-L+1 : p]
        start = p - lookback_L + 1
        if start < 0:
            continue
        hist = df["P_farm"].iloc[start : p + 1].to_numpy(dtype=float)
        if np.any(~np.isfinite(hist)):
            continue

        try:
            model = ARIMA(hist, order=order, trend=trend)
            res = model.fit()
            fc = res.forecast(steps=horizon_H)
            yhat[j, :] = np.array(fc, dtype=np.float32)
            used += 1
        except Exception:
            # 拟合失败就跳过（该样本mask会置空）
            continue

    # 没跑到的样本不参与评估
    ok_pred = np.isfinite(yhat).all(axis=1)
    mask2 = mask & ok_pred.reshape(-1, 1)

    m = masked_mae_rmse(y_true=y, y_pred=yhat, mask=mask2)
    out = {
        "split": args.split,
        "order": list(order),
        "trend": trend,
        "max_samples": max_samples,
        "used_samples": int(used),
        "n_samples": int(N),
        "valid_points": int(mask2.sum()),
        **m,
    }

    metrics_path = run_dir / f"metrics_{args.split}.yaml"
    with metrics_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, allow_unicode=True, sort_keys=False)

    pred_path = run_dir / f"pred_{args.split}.npz"
    np.savez(pred_path, y=y, yhat=yhat, mask=mask2, t0=t0.astype("datetime64[ns]"))

    print(f"\n[OK] ARIMA on {args.split}: used_samples={used} / {len(idx)} (subset)")
    print(f"  MAE : {out['mae']:.6f}")
    print(f"  RMSE: {out['rmse']:.6f}")
    print(f"  Score={out['score']:.6f}")
    print(f"[OK] saved {metrics_path}")
    print(f"[OK] saved {pred_path}")


if __name__ == "__main__":
    main()
