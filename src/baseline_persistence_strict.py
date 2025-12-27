import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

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
    run_dir = Path(cfg.get("output", {}).get("run_dir", "outputs/runs")) / "persistence_strict"
    ensure_dir(run_dir)

    # 1) 读窗口数据（y/mask/t0）
    z = np.load(dataset_dir / f"farm_{args.split}.npz", allow_pickle=True)
    y = z["y"].astype(np.float32)        # [N,H]
    mask = z["mask"].astype(bool)        # [N,H]
    t0 = pd.to_datetime(z["t0"])         # [N]

    # 2) 从 processed split 里查到真实的 P_farm(t0)
    split_df = pd.read_parquet(proc_dir / f"farm_{args.split}.parquet")
    split_df["Tmstamp"] = pd.to_datetime(split_df["Tmstamp"], errors="coerce")
    s_map = split_df.set_index("Tmstamp")["P_farm"].astype(float)

    p_now = s_map.reindex(t0).to_numpy(dtype=np.float32)  # [N]
    ok_now = np.isfinite(p_now)

    # 3) persistence 预测：yhat(t+k) = P_farm(t0)
    yhat = np.repeat(p_now.reshape(-1, 1), repeats=y.shape[1], axis=1)

    # 如果 t0 查不到值，则该样本不参与评估
    mask2 = mask & ok_now.reshape(-1, 1)

    m = masked_mae_rmse(y_true=y, y_pred=yhat, mask=mask2)

    out = {
        "split": args.split,
        "n_samples": int(y.shape[0]),
        "valid_points": int(mask2.sum()),
        **m,
    }

    metrics_path = run_dir / f"metrics_{args.split}.yaml"
    with metrics_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, allow_unicode=True, sort_keys=False)

    print(f"[OK] Persistence(strict) on {args.split}:")
    print(f"  samples={out['n_samples']:,}  valid_points={out['valid_points']:,}")
    print(f"  MAE : {out['mae']:.6f}")
    print(f"  RMSE: {out['rmse']:.6f}")
    print(f"  Score={out['score']:.6f}")
    print(f"[OK] saved {metrics_path}")


if __name__ == "__main__":
    main()
