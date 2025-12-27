import argparse
from pathlib import Path
import yaml
import numpy as np

from farm_dataset import masked_mae_rmse


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def load_npz(path: Path):
    z = np.load(path, allow_pickle=True)
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    run_root = Path(cfg.get("output", {}).get("run_dir", "outputs/runs"))
    out_path = run_root / "summary_test.yaml"

    results = {}

    # 1) persistence_strict（已经是 raw 指标）
    p_path = run_root / "persistence_strict" / "metrics_test.yaml"
    if p_path.exists():
        with p_path.open("r", encoding="utf-8") as f:
            results["persistence_strict"] = yaml.safe_load(f)

    # 2) arima（已经是 raw 指标）
    a_path = run_root / "arima" / "metrics_test.yaml"
    if a_path.exists():
        with a_path.open("r", encoding="utf-8") as f:
            results["arima"] = yaml.safe_load(f)

    # 3) gru：用 pred_test.npz 里的 raw y/yhat/mask 重新算
    g_pred = run_root / "gru" / "pred_test.npz"
    if g_pred.exists():
        z = load_npz(g_pred)
        y = z["y"].astype(np.float32)
        yhat = z["yhat"].astype(np.float32)
        mask = z["mask"].astype(bool)
        m = masked_mae_rmse(y_true=y, y_pred=yhat, mask=mask)
        results["gru"] = {
            "split": "test",
            "valid_points": int(mask.sum()),
            **m
        }

    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(results, f, allow_unicode=True, sort_keys=False)

    print("[OK] saved", out_path)
    for k, v in results.items():
        if isinstance(v, dict) and "mae" in v:
            print(f"{k:>18s}  MAE={v['mae']:.3f}  RMSE={v['rmse']:.3f}  Score={v['score']:.3f}")


if __name__ == "__main__":
    main()
