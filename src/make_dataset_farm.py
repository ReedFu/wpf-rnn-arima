import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

from farm_dataset import add_time_features, build_windows, fit_scaler_on_train


def load_yaml(p: Path) -> dict:
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def maybe_fillna(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "none":
        return df
    if mode == "ffill":
        return df.sort_values("Tmstamp").ffill()
    raise ValueError(f"Unknown fillna mode: {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--use_p_farm_in", type=int, default=1)
    ap.add_argument("--use_meteo", type=int, default=1)
    ap.add_argument("--use_time", type=int, default=1)
    ap.add_argument("--use_valid_ratio", type=int, default=1)
    args = ap.parse_args()


    cfg = load_yaml(Path(args.config))
    proc_dir = Path(cfg["output"]["dir"])              # outputs/processed
    dataset_dir = Path(cfg["output"].get("dataset_dir", "outputs/datasets"))
    ensure_dir(dataset_dir)

    lookback_L = int(cfg["time"]["lookback_L"])
    horizon_H = int(cfg["time"]["horizon_H"])
    freq_minutes = int(cfg["time"]["freq_minutes"])
    strict_contiguous = bool(cfg.get("dataset", {}).get("strict_contiguous", True))
    fillna_mode = str(cfg.get("dataset", {}).get("fillna", "ffill"))
    add_time = bool(int(args.use_time))
    target_scale_mode = str(cfg.get("dataset", {}).get("target_scale", "p995"))

    # 读取 split
    train = pd.read_parquet(proc_dir / "farm_train.parquet")
    val = pd.read_parquet(proc_dir / "farm_val.parquet")
    test = pd.read_parquet(proc_dir / "farm_test.parquet")

    for df in (train, val, test):
        df["Tmstamp"] = pd.to_datetime(df["Tmstamp"], errors="coerce")

    # ===== feature ablation switches =====
    use_p_farm_in = bool(int(args.use_p_farm_in))
    use_meteo = bool(int(args.use_meteo))
    use_time = bool(int(args.use_time))
    use_valid_ratio = bool(int(args.use_valid_ratio))

    # 1) 时间特征（按开关决定是否添加）
    if use_time:
        train = add_time_features(train)
        val = add_time_features(val)
        test = add_time_features(test)

    # 2) 输入功率特征：P_farm_in（不覆盖目标 P_farm）
    for df_ in (train, val, test):
        if use_p_farm_in:
            df_["P_farm_in"] = df_["P_farm"]
        else:
            if "P_farm_in" in df_.columns:
                df_.drop(columns=["P_farm_in"], inplace=True)

    # 3) valid_ratio 特征
    for df_ in (train, val, test):
        if (not use_valid_ratio) and ("valid_ratio" in df_.columns):
            df_.drop(columns=["valid_ratio"], inplace=True)

    # 4) meteo 特征：列名含 "_mean" 或以 "_sin_mean/_cos_mean" 结尾视为 meteo
    def drop_meteo_cols(df):
        meteo_cols = []
        for c in df.columns:
            if c.endswith("_mean") or c.endswith("_sin_mean") or c.endswith("_cos_mean"):
                meteo_cols.append(c)
        if meteo_cols:
            df.drop(columns=meteo_cols, inplace=True)
        return meteo_cols

    if not use_meteo:
        drop_meteo_cols(train)
        drop_meteo_cols(val)
        drop_meteo_cols(test)

    # 5) 最终特征列：排除 Tmstamp / 目标列 P_farm / mask列 is_valid_time
    drop_cols = {"Tmstamp", "P_farm", "is_valid_time"}
    feature_cols = [c for c in train.columns if c not in drop_cols]


    # 缺失填充（只填特征列和 valid_ratio 等；P_farm 不填）
    train = maybe_fillna(train, fillna_mode)
    val = maybe_fillna(val, fillna_mode)
    test = maybe_fillna(test, fillna_mode)

    # scaler（只用 train 拟合）
    scaler = fit_scaler_on_train(train, feature_cols)
    scaler_path = dataset_dir / f"scaler_{args.tag}.npz"
    scaler.save(scaler_path)

    # 目标缩放（只用 train 统计，后续训练 RNN 更稳定）
    if target_scale_mode == "p995":
        scale = float(np.nanquantile(train["P_farm"].to_numpy(dtype=float), 0.995))
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
    else:
        scale = 1.0

    def pack(split_name: str, df: pd.DataFrame):
        # 标准化特征
        x_raw = df[feature_cols].to_numpy(dtype=np.float32)
        x = (x_raw - scaler.mean.astype(np.float32)) / scaler.std.astype(np.float32)
        df2 = df.copy()
        df2[feature_cols] = x

        X, y, mask, t0 = build_windows(
            df2,
            feature_cols=feature_cols,
            target_col="P_farm",
            valid_col="is_valid_time",
            lookback_L=lookback_L,
            horizon_H=horizon_H,
            freq_minutes=freq_minutes,
            strict_contiguous=strict_contiguous,
        )

        y_scaled = y / scale
        out_path = dataset_dir / f"farm_{split_name}_{args.tag}.npz"
        np.savez(
            out_path,
            X=X.astype(np.float32),
            y=y.astype(np.float32),
            y_scaled=y_scaled.astype(np.float32),
            mask=mask.astype(np.bool_),
            t0=t0.astype("datetime64[ns]"),
            feature_cols=np.array(feature_cols, dtype=object),
            scale=np.array([scale], dtype=np.float32),
            lookback_L=np.array([lookback_L], dtype=np.int32),
            horizon_H=np.array([horizon_H], dtype=np.int32),
            freq_minutes=np.array([freq_minutes], dtype=np.int32),
        )
        print(f"[OK] saved {out_path}  X={X.shape}  y={y.shape}  valid_points={mask.sum():,}")

    pack("train", train)
    pack("val", val)
    pack("test", test)

    meta = {
        "feature_cols": feature_cols,
        "lookback_L": lookback_L,
        "horizon_H": horizon_H,
        "freq_minutes": freq_minutes,
        "strict_contiguous": strict_contiguous,
        "fillna": fillna_mode,
        "add_time_features": add_time,
        "target_scale_mode": target_scale_mode,
        "target_scale_value": scale,
        "dataset_dir": str(dataset_dir),
        "processed_dir": str(proc_dir),
    }
    meta_path = dataset_dir / f"dataset_meta_{args.tag}.yaml"
    with meta_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, allow_unicode=True, sort_keys=False)
    print(f"[OK] saved {meta_path}")
    print(f"[OK] saved {scaler_path}")


if __name__ == "__main__":
    main()
