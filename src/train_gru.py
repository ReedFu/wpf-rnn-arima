import argparse
from pathlib import Path
import yaml
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from farm_dataset import masked_mae_rmse


class NPZDataset(Dataset):
    def __init__(self, npz_path: Path, use_scaled_target: bool = True):
        z = np.load(npz_path, allow_pickle=True)
        self.X = z["X"].astype(np.float32)                 # [N,L,F]
        self.y = (z["y_scaled"] if use_scaled_target else z["y"]).astype(np.float32)  # [N,H]
        self.mask = z["mask"].astype(np.bool_)             # [N,H]
        self.scale = float(z["scale"][0])
        self.use_scaled_target = use_scaled_target

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.mask[idx]


class GRUForecaster(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float, horizon_H: int):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, horizon_H)

    def forward(self, x):
        # x: [B,L,F]
        out, _ = self.gru(x)          # [B,L,Hid]
        last = out[:, -1, :]          # [B,Hid]
        yhat = self.head(last)        # [B,H]
        return yhat


def masked_mae_loss(yhat, y, mask):
    # yhat/y: [B,H], mask: [B,H] bool
    m = mask.float()
    denom = m.sum().clamp_min(1.0)
    return (torch.abs(yhat - y) * m).sum() / denom


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, yhats, masks = [], [], []
    for X, y, mask in loader:
        X = X.to(device)
        y = y.to(device)
        mask = mask.to(device)
        yhat = model(X)
        ys.append(y.cpu().numpy())
        yhats.append(yhat.cpu().numpy())
        masks.append(mask.cpu().numpy())
    y_all = np.concatenate(ys, axis=0)
    yhat_all = np.concatenate(yhats, axis=0)
    mask_all = np.concatenate(masks, axis=0)
    return y_all, yhat_all, mask_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="base")
    args = ap.parse_args()


    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dataset_dir = Path(cfg.get("output", {}).get("dataset_dir", "outputs/datasets"))
    run_dir = Path(cfg.get("output", {}).get("run_dir", "outputs/runs")) / f"gru_{args.tag}"
    run_dir.mkdir(parents=True, exist_ok=True)

    use_scaled = bool(cfg.get("gru", {}).get("use_scaled_target", True))
    batch_size = int(cfg.get("gru", {}).get("batch_size", 256))
    lr = float(cfg.get("gru", {}).get("lr", 1e-3))
    max_epochs = int(cfg.get("gru", {}).get("max_epochs", 20))
    patience = int(cfg.get("gru", {}).get("patience", 3))
    weight_decay = float(cfg.get("gru", {}).get("weight_decay", 0.0))
    grad_clip = float(cfg.get("gru", {}).get("grad_clip", 1.0))

    hidden_size = int(cfg.get("gru", {}).get("hidden_size", 128))
    num_layers = int(cfg.get("gru", {}).get("num_layers", 1))
    dropout = float(cfg.get("gru", {}).get("dropout", 0.1))
    horizon_H = int(cfg["time"]["horizon_H"])

    train_ds = NPZDataset(dataset_dir / f"farm_train_{args.tag}.npz", use_scaled_target=use_scaled)
    val_ds   = NPZDataset(dataset_dir / f"farm_val_{args.tag}.npz", use_scaled_target=use_scaled)
    test_ds  = NPZDataset(dataset_dir / f"farm_test_{args.tag}.npz", use_scaled_target=use_scaled)

    # 统一 scale（都来自 train 的 p995）
    scale = train_ds.scale

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_size = train_ds.X.shape[2]

    model = GRUForecaster(input_size, hidden_size, num_layers, dropout, horizon_H).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = float("inf")
    best_path = run_dir / "best.pt"
    bad = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        losses = []
        for X, y, mask in train_loader:
            X = X.to(device)
            y = y.to(device)
            mask = mask.to(device)

            opt.zero_grad(set_to_none=True)
            yhat = model(X)
            loss = masked_mae_loss(yhat, y, mask)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            losses.append(loss.item())

        # val
        yv, yvhat, mv = evaluate(model, val_loader, device)
        val_metrics = masked_mae_rmse(yv, yvhat, mv)
        val_score = val_metrics["score"]

        print(f"[E{epoch:02d}] train_loss={np.mean(losses):.6f}  val_score={val_score:.6f}  (scaled={use_scaled})")

        if val_score < best_val - 1e-6:
            best_val = val_score
            bad = 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "scale": scale}, best_path)
            print(f"  [OK] saved best -> {best_path}")
        else:
            bad += 1
            if bad >= patience:
                print(f"[STOP] early stopping at epoch {epoch}")
                break

    # load best
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])

    # test eval
    yt, ythat, mt = evaluate(model, test_loader, device)
    test_metrics = masked_mae_rmse(yt, ythat, mt)

    # 反缩放后保存预测（便于和 P_farm 同量纲比较）
    if use_scaled:
        yt_raw = yt * scale
        ythat_raw = ythat * scale
    else:
        yt_raw = yt
        ythat_raw = ythat

    out = {
        "split": "test",
        "device": str(device),
        "use_scaled_target": use_scaled,
        "scale": float(scale),
        **test_metrics,
    }

    metrics_path = run_dir / "metrics_test.yaml"
    with metrics_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, allow_unicode=True, sort_keys=False)

    pred_path = run_dir / "pred_test.npz"
    np.savez(pred_path, y=yt_raw, yhat=ythat_raw, mask=mt)

    print("\n[OK] GRU test:")
    print(f"  MAE : {out['mae']:.6f}")
    print(f"  RMSE: {out['rmse']:.6f}")
    print(f"  Score={out['score']:.6f}")
    print(f"[OK] saved {metrics_path}")
    print(f"[OK] saved {pred_path}")


if __name__ == "__main__":
    main()
