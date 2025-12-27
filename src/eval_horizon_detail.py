import argparse
from pathlib import Path
import yaml
import numpy as np

from farm_dataset import masked_mae_rmse


def load_yaml(p: Path):
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_yaml(Path(args.config))
    run_root = Path(cfg.get("output", {}).get("run_dir", "outputs/runs"))
    out_path = run_root / "summary_test_detail.yaml"

    detail = {}

    def add_from_pred(name: str, pred_npz: Path):
        if not pred_npz.exists():
            return
        z = np.load(pred_npz, allow_pickle=True)
        y = z["y"].astype(np.float32)
        yhat = z["yhat"].astype(np.float32)
        mask = z["mask"].astype(bool)
        m = masked_mae_rmse(y, yhat, mask)
        detail[name] = {
            "valid_points": int(mask.sum()),
            **m
        }

    # persistence_strict 没有 pred 文件，我们直接读 metrics（里面也有 per-horizon 吗？没有的话就略过）
    p_metrics = run_root / "persistence_strict" / "metrics_test.yaml"
    if p_metrics.exists():
        with p_metrics.open("r", encoding="utf-8") as f:
            pm = yaml.safe_load(f)
        # pm 本身含 mae/rmse/score，但不一定含 *_h
        detail["persistence_strict"] = pm

    # arima/gru 用 pred 重算，确保含 per-horizon
    add_from_pred("arima", run_root / "arima" / "pred_test.npz")
    add_from_pred("gru", run_root / "gru" / "pred_test.npz")

    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(detail, f, allow_unicode=True, sort_keys=False)

    print("[OK] saved", out_path)
    for k, v in detail.items():
        if isinstance(v, dict) and "score_h" in v and v["score_h"]:
            s = v["score_h"]
            print(f"{k:>18s}  score_h:", ", ".join([f"{x:.1f}" if np.isfinite(x) else "nan" for x in s]))


if __name__ == "__main__":
    main()
