import argparse
from pathlib import Path

import numpy as np
import pandas as pd

def safe_to_datetime(s: pd.Series) -> pd.Series:
    # 数据里通常是形如 "2020-01-03 04:25:00"
    return pd.to_datetime(s, errors="coerce")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to sdwpf parquet file")
    parser.add_argument("--nrows", type=int, default=200_000, help="Rows to sample for checks (read head nrows)")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input parquet not found: {in_path.resolve()}")

    print(f"[INFO] Reading parquet head: nrows={args.nrows}")
    # 只读部分行用于体检，避免爆内存
    df = pd.read_parquet(in_path, engine="pyarrow")
    print(f"[INFO] Full loaded rows={len(df):,} cols={df.shape[1]} (If OOM, see tips below)")

    # 如果你机器内存紧张：把上面 read_parquet 改成 columns + 再 head
    if args.nrows < len(df):
        df = df.head(args.nrows).copy()

    print("\n[SCHEMA] columns:")
    print(df.columns.tolist())

    # 基本列检查
    required = {"TurbID", "Tmstamp", "Patv"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # 时间范围、机组数量
    ts = safe_to_datetime(df["Tmstamp"])
    turb_ids = df["TurbID"].dropna().unique()
    print("\n[BASIC]")
    print(f"  sample_rows: {len(df):,}")
    print(f"  unique TurbID (sample): {len(turb_ids):,}")
    print(f"  Tmstamp parse NaT: {ts.isna().mean():.4%}")
    if ts.notna().any():
        print(f"  Tmstamp range (sample): {ts.min()}  ->  {ts.max()}")

    # Patv 负值统计（方案里要求 Patv<0 置0）
    patv = pd.to_numeric(df["Patv"], errors="coerce")
    neg = (patv < 0).sum()
    nan_patv = patv.isna().sum()
    print("\n[TARGET Patv]")
    print(f"  Patv NaN: {nan_patv:,} ({nan_patv/len(df):.4%})")
    print(f"  Patv < 0 count: {neg:,} ({neg/len(df):.4%})")
    if patv.notna().any():
        q = np.nanquantile(patv.values, [0, 0.5, 0.9, 0.99, 1.0])
        print(f"  Patv quantiles [0,50,90,99,100]%: {q}")

    # Unknown/Abnormal 规则涉及列是否存在（先体检存在性）
    rule_cols = ["Wspd", "Pab1", "Pab2", "Pab3", "Ndir", "Wdir"]
    present = [c for c in rule_cols if c in df.columns]
    absent = [c for c in rule_cols if c not in df.columns]
    print("\n[RULE COLS]")
    print(f"  present: {present}")
    print(f"  absent : {absent}")

    # 缺失率排行（前10）
    miss_rate = df.isna().mean().sort_values(ascending=False)
    print("\n[MISSING RATE TOP10]")
    print(miss_rate.head(10).to_string())

    print("\n[OK] data check finished.")

if __name__ == "__main__":
    main()
