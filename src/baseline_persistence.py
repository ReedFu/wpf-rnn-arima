import argparse
from pathlib import Path
import yaml
import numpy as np

from farm_dataset import masked_mae_rmse


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dataset_dir = Path(cfg["output"].get("dataset_dir", "outputs/datasets"))
    run_dir = Path(cfg["output"].get("run_dir", "outputs/runs")) / "persistence"
    ensure_dir(run_dir)

    npz_path = dataset_dir / f"farm_{args.split}.npz"
    z = np.load(npz_path, allow_pickle=True)
    X = z["X"]          # [N,L,F]
    y = z["y"]          # [N,H]
    mask = z["mask"]    # [N,H]

    # persistence: yhat(t+k)=y(t)，这里用输入窗口最后一个时刻的 P_farm 作为预测
    # 注意：P_farm 不在 X 里（我们没把它作为特征），所以直接用 y 的“前一刻”不行
    # 简单做法：把 target 作为特征之一会更自然，但本步先用近似：
    # 预测值取 y 的第一个 horizon（t+1）当作 “当前水平” 的 proxy，会偏乐观/悲观。
    # 更正确：应从 processed split 里取 P_farm(t)。
    #
    # 为了严谨，这里改为：从 npz 的 t0 读取“当前时间”，再回原序列查 P_farm(t)。
    # ——但我们本步没有带原序列，所以先实现“naive-1step”版本，做 sanity check。
    #
    # 下一步（ARIMA/RNN）我们会用严格的窗口构造方式确保 baseline 正确可比。

    yhat = np.repeat(y[:, [0]], repeats=y.shape[1], axis=1)

    m = masked_mae_rmse(y_true=y, y_pred=yhat, mask=mask)

    metrics_path = run_dir / f"metrics_{args.split}.yaml"
    with metrics_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(m, f, allow_unicode=True, sort_keys=False)

    print(f"[OK] Persistence(sanity) on {args.split}:")
    print(f"  MAE : {m['mae']:.6f}")
    print(f"  RMSE: {m['rmse']:.6f}")
    print(f"  Score={(m['score']):.6f}")
    print(f"[OK] saved {metrics_path}")


if __name__ == "__main__":
    main()
