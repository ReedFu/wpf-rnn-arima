import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

from farm_dataset import masked_mae_rmse


def eval_pred(npz_path: Path) -> dict:
    z = np.load(npz_path, allow_pickle=True)
    y = z["y"].astype(np.float32)
    yhat = z["yhat"].astype(np.float32)
    mask = z["mask"].astype(bool)
    m = masked_mae_rmse(y, yhat, mask)
    return {"valid_points_total": int(mask.sum()), **m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs/runs")
    ap.add_argument("--pairs", nargs="+", required=True)
    # format: name=relative/path/to/pred_test.npz
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    detail_rows = []

    for item in args.pairs:
        if "=" not in item:
            raise ValueError("Each pair must be name=path")
        name, rel = item.split("=", 1)
        p = Path(rel)
        if not p.is_absolute():
            p = Path(".") / rel
        if not p.exists():
            print(f"[WARN] missing {p}, skip")
            continue

        m = eval_pred(p)
        rows.append({
            "model": name,
            "valid_points_total": m["valid_points_total"],
            "mae": m["mae"],
            "rmse": m["rmse"],
            "score": m["score"],
        })

        for h, (mae_h, rmse_h, score_h) in enumerate(zip(m["mae_h"], m["rmse_h"], m["score_h"]), start=1):
            detail_rows.append({
                "model": name,
                "horizon_step": h,
                "mae": mae_h,
                "rmse": rmse_h,
                "score": score_h,
            })

    df = pd.DataFrame(rows).sort_values("score")
    df_detail = pd.DataFrame(detail_rows).sort_values(["model", "horizon_step"])

    out_csv = out_dir / "compare_models_overall.csv"
    out_detail = out_dir / "compare_models_detail.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    df_detail.to_csv(out_detail, index=False, encoding="utf-8-sig")

    out_yaml = out_dir / "compare_models_overall.yaml"
    with out_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(df.to_dict(orient="records"), f, allow_unicode=True, sort_keys=False)

    print(f"[OK] saved {out_csv}")
    print(f"[OK] saved {out_detail}")
    print(f"[OK] saved {out_yaml}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
