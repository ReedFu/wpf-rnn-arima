import argparse
from pathlib import Path
import yaml
import pandas as pd


def load_yaml(p: Path) -> dict:
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--in_yaml", default="", help="optional: path to summary_test_detail.yaml")
    args = ap.parse_args()

    cfg = load_yaml(Path(args.config))
    run_root = Path(cfg.get("output", {}).get("run_dir", "outputs/runs"))

    freq_minutes = int(cfg["time"]["freq_minutes"])
    H = int(cfg["time"]["horizon_H"])

    in_yaml = Path(args.in_yaml) if args.in_yaml else (run_root / "summary_test_detail.yaml")
    if not in_yaml.exists():
        raise FileNotFoundError(f"Not found: {in_yaml} (please run eval_horizon_detail.py first)")

    detail = load_yaml(in_yaml)

    rows = []
    for model, m in detail.items():
        if not isinstance(m, dict):
            continue
        mae_h = m.get("mae_h", None)
        rmse_h = m.get("rmse_h", None)
        score_h = m.get("score_h", None)
        valid_points = m.get("valid_points", None)

        # 只要任一 per-horizon 存在，就导出到 H 行
        for h in range(1, H + 1):
            i = h - 1
            row = {
                "model": model,
                "horizon_step": h,
                "horizon_minutes": h * freq_minutes,
                "valid_points_total": valid_points,
                "mae": (mae_h[i] if isinstance(mae_h, list) and len(mae_h) >= h else None),
                "rmse": (rmse_h[i] if isinstance(rmse_h, list) and len(rmse_h) >= h else None),
                "score": (score_h[i] if isinstance(score_h, list) and len(score_h) >= h else None),
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = run_root / "summary_test_detail.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # 额外：也输出 overall 的 CSV（可选但很实用）
    overall_rows = []
    for model, m in detail.items():
        if not isinstance(m, dict):
            continue
        if "mae" in m and "rmse" in m and "score" in m:
            overall_rows.append({
                "model": model,
                "valid_points_total": m.get("valid_points", None),
                "mae": m["mae"],
                "rmse": m["rmse"],
                "score": m["score"],
            })
    df_overall = pd.DataFrame(overall_rows)
    out_overall = run_root / "summary_test_overall.csv"
    df_overall.to_csv(out_overall, index=False, encoding="utf-8-sig")

    print(f"[OK] saved {out_csv}")
    print(f"[OK] saved {out_overall}")
    print(df.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
