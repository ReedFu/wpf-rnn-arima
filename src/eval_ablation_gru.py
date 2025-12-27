import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

from farm_dataset import masked_mae_rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tags", nargs="+", required=True)  # e.g. base no_meteo no_time ...
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    run_root = Path(cfg.get("output", {}).get("run_dir", "outputs/runs"))
    freq = int(cfg["time"]["freq_minutes"])
    H = int(cfg["time"]["horizon_H"])

    rows_overall = []
    rows_detail = []

    for tag in args.tags:
        pred_path = run_root / f"gru_{tag}" / "pred_test.npz"
        if not pred_path.exists():
            print(f"[WARN] missing {pred_path}, skip")
            continue
        z = np.load(pred_path, allow_pickle=True)
        y = z["y"].astype(np.float32)
        yhat = z["yhat"].astype(np.float32)
        mask = z["mask"].astype(bool)

        m = masked_mae_rmse(y, yhat, mask)

        rows_overall.append({
            "tag": tag,
            "valid_points_total": int(mask.sum()),
            "mae": m["mae"],
            "rmse": m["rmse"],
            "score": m["score"],
        })

        for h in range(1, H + 1):
            i = h - 1
            rows_detail.append({
                "tag": tag,
                "horizon_step": h,
                "horizon_minutes": h * freq,
                "mae": m["mae_h"][i],
                "rmse": m["rmse_h"][i],
                "score": m["score_h"][i],
            })

    df_o = pd.DataFrame(rows_overall).sort_values("score")
    df_d = pd.DataFrame(rows_detail).sort_values(["tag", "horizon_step"])

    out_o = run_root / "ablation_gru_test_overall.csv"
    out_d = run_root / "ablation_gru_test_detail.csv"
    df_o.to_csv(out_o, index=False, encoding="utf-8-sig")
    df_d.to_csv(out_d, index=False, encoding="utf-8-sig")

    print(f"[OK] saved {out_o}")
    print(f"[OK] saved {out_d}")
    print(df_o.to_string(index=False))


if __name__ == "__main__":
    main()
