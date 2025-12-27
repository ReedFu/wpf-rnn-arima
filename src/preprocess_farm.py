import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

import pyarrow.dataset as ds
from tqdm import tqdm


FEATURE_COLS = [
    "Wspd", "Wdir", "Etmp",
    "Itmp", "Ndir", "Pab1", "Pab2", "Pab3", "Prtv",
    "T2m", "Sp", "RelH", "Wspd_w", "Wdir_w", "Tp",
]

DIR_COLS = ["Wdir", "Ndir", "Wdir_w"]  # 方向类：用 sin/cos 做 circular mean


def load_yaml(p: Path) -> dict:
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to yaml config")
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))
    parquet_path = Path(cfg["data"]["parquet_path"])
    batch_size = int(cfg["data"].get("batch_size", 200000))

    power_sum_mode = cfg.get("preprocess", {}).get("power_sum_mode", "all")
    min_valid_ratio = float(cfg.get("preprocess", {}).get("min_valid_ratio", 0.9))

    out_dir = Path(cfg.get("output", {}).get("dir", "outputs/processed"))
    ensure_dir(out_dir)

    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet not found: {parquet_path.resolve()}")

    dataset = ds.dataset(str(parquet_path), format="parquet")
    schema_cols = set(dataset.schema.names)

    # 必需列
    required = {"TurbID", "Tmstamp", "Patv", "Wspd", "Pab1", "Pab2", "Pab3", "Ndir", "Wdir"}
    missing = required - schema_cols
    if missing:
        raise ValueError(f"Missing required columns in parquet: {missing}")

    # 实际读取列：必需列 + 可用特征列
    use_cols = ["TurbID", "Tmstamp", "Patv"] + [c for c in FEATURE_COLS if c in schema_cols]
    use_cols = list(dict.fromkeys(use_cols))  # 去重保持顺序

    scanner = dataset.scanner(columns=use_cols, batch_size=batch_size)

    global_agg = None
    rows_seen = 0

    pbar = tqdm(desc="Scanning parquet batches", unit="rows")

    for batch in scanner.to_batches():
        pdf = batch.to_pandas()
        rows_seen += len(pdf)
        pbar.update(len(pdf))

        # 时间解析
        ts = pd.to_datetime(pdf["Tmstamp"], errors="coerce")
        pdf = pdf.loc[ts.notna()].copy()
        if len(pdf) == 0:
            continue
        pdf["_ts"] = ts.loc[ts.notna()].values

        # Patv 负值置0
        patv = pd.to_numeric(pdf["Patv"], errors="coerce").astype(float)
        patv = np.where(np.isfinite(patv) & (patv < 0), 0.0, patv)

        # 规则所需列
        wspd = pd.to_numeric(pdf.get("Wspd"), errors="coerce").astype(float)
        pab1 = pd.to_numeric(pdf.get("Pab1"), errors="coerce").astype(float)
        pab2 = pd.to_numeric(pdf.get("Pab2"), errors="coerce").astype(float)
        pab3 = pd.to_numeric(pdf.get("Pab3"), errors="coerce").astype(float)
        ndir = pd.to_numeric(pdf.get("Ndir"), errors="coerce").astype(float)
        wdir = pd.to_numeric(pdf.get("Wdir"), errors="coerce").astype(float)

        # Unknown / Abnormal
        unknown = ((patv <= 0) & (wspd > 2.5)) | (pab1 > 89) | (pab2 > 89) | (pab3 > 89)
        abnormal = (ndir < -720) | (ndir > 720) | (wdir < -180) | (wdir > 180)

        valid = np.isfinite(patv) & (~unknown) & (~abnormal)

        # 批内按时间聚合
        gb = pdf.groupby("_ts", sort=False)
        idx = gb.size().index

        g = pd.DataFrame(index=idx)
        g["turb_count"] = gb.size().astype(float)

        # 功率求和
        s_patv = pd.Series(patv, index=pdf.index)
        g["patv_sum_all"] = s_patv.groupby(pdf["_ts"]).sum().reindex(idx).fillna(0.0)

        s_valid = pd.Series(valid.astype(int), index=pdf.index)
        g["valid_turb_count"] = s_valid.groupby(pdf["_ts"]).sum().reindex(idx).fillna(0.0)

        g["patv_sum_valid"] = (
            s_patv.loc[valid].groupby(pdf.loc[valid, "_ts"]).sum().reindex(idx).fillna(0.0)
        )

        # 连续特征：sum + count -> mean
        for col in [c for c in FEATURE_COLS if (c in schema_cols and c not in DIR_COLS)]:
            s = pd.to_numeric(pdf[col], errors="coerce").astype(float)
            g[f"{col}_sum"] = s.groupby(pdf["_ts"]).sum().reindex(idx).fillna(0.0)
            g[f"{col}_cnt"] = s.groupby(pdf["_ts"]).count().reindex(idx).fillna(0.0)

        # 方向特征：对角度做 circular mean（按“度”处理：Wdir规则也是[-180,180]）
        for col in [c for c in DIR_COLS if c in schema_cols]:
            ang = pd.to_numeric(pdf[col], errors="coerce").astype(float)
            rad = np.deg2rad(ang)
            sinv = np.sin(rad)
            cosv = np.cos(rad)
            g[f"{col}_sin_sum"] = sinv.groupby(pdf["_ts"]).sum().reindex(idx).fillna(0.0)
            g[f"{col}_cos_sum"] = cosv.groupby(pdf["_ts"]).sum().reindex(idx).fillna(0.0)
            g[f"{col}_dir_cnt"] = ang.groupby(pdf["_ts"]).count().reindex(idx).fillna(0.0)

        # 合并到全局（跨批次累加）
        if global_agg is None:
            global_agg = g
        else:
            global_agg = global_agg.add(g, fill_value=0.0)

    pbar.close()

    if global_agg is None or len(global_agg) == 0:
        raise RuntimeError("No data aggregated. Check input parquet / timestamp parsing.")

    # 计算最终风场级序列
    global_agg = global_agg.sort_index()
    out = pd.DataFrame(index=global_agg.index)
    out.index.name = "Tmstamp"

    out["valid_ratio"] = np.where(
        global_agg["turb_count"] > 0,
        global_agg["valid_turb_count"] / global_agg["turb_count"],
        np.nan,
    )

    if power_sum_mode == "valid_only":
        out["P_farm"] = global_agg["patv_sum_valid"]
    else:
        out["P_farm"] = global_agg["patv_sum_all"]

    # 均值特征
    for col in [c for c in FEATURE_COLS if (c in schema_cols and c not in DIR_COLS)]:
        ssum = global_agg.get(f"{col}_sum")
        scnt = global_agg.get(f"{col}_cnt")
        if ssum is None or scnt is None:
            continue
        out[f"{col}_mean"] = np.where(scnt > 0, ssum / scnt, np.nan)

    # 方向特征：输出 sin/cos mean（更适合 RNN）
    for col in [c for c in DIR_COLS if c in schema_cols]:
        ssum = global_agg.get(f"{col}_sin_sum")
        csum = global_agg.get(f"{col}_cos_sum")
        ccnt = global_agg.get(f"{col}_dir_cnt")
        if ssum is None or csum is None or ccnt is None:
            continue
        out[f"{col}_sin_mean"] = np.where(ccnt > 0, ssum / ccnt, np.nan)
        out[f"{col}_cos_mean"] = np.where(ccnt > 0, csum / ccnt, np.nan)

    # 风场级“可评估时间点”标记
    out["is_valid_time"] = (out["valid_ratio"] >= min_valid_ratio) & out["P_farm"].notna()

    # 保存全量风场序列
    farm_series_path = out_dir / "farm_series.parquet"
    out.reset_index().to_parquet(farm_series_path, index=False)
    print(f"\n[OK] saved: {farm_series_path}  rows={len(out):,}  cols={out.shape[1]:,}")

    # 时间切分
    train_ratio = float(cfg.get("split", {}).get("train_ratio", 0.7))
    val_ratio = float(cfg.get("split", {}).get("val_ratio", 0.2))
    test_ratio = float(cfg.get("split", {}).get("test_ratio", 0.1))
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("split ratios must sum to 1.0")

    n = len(out)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = out.iloc[:n_train].copy()
    val = out.iloc[n_train:n_train + n_val].copy()
    test = out.iloc[n_train + n_val:].copy()

    train_path = out_dir / "farm_train.parquet"
    val_path = out_dir / "farm_val.parquet"
    test_path = out_dir / "farm_test.parquet"
    train.reset_index().to_parquet(train_path, index=False)
    val.reset_index().to_parquet(val_path, index=False)
    test.reset_index().to_parquet(test_path, index=False)

    # meta
    meta = {
        "rows_total": int(n),
        "time_min": str(out.index.min()),
        "time_max": str(out.index.max()),
        "power_sum_mode": power_sum_mode,
        "min_valid_ratio": min_valid_ratio,
        "valid_time_ratio": float(out["is_valid_time"].mean()),
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "test_rows": int(len(test)),
        "parquet_scanned_rows": int(rows_seen),
        "columns": list(out.columns),
    }
    meta_path = out_dir / "meta.yaml"
    with meta_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, allow_unicode=True, sort_keys=False)

    print(f"[OK] saved splits: {train_path.name}, {val_path.name}, {test_path.name}")
    print(f"[OK] saved meta : {meta_path}")
    print(f"[STATS] valid_time_ratio={meta['valid_time_ratio']:.4%}  (is_valid_time mean)")

if __name__ == "__main__":
    main()
