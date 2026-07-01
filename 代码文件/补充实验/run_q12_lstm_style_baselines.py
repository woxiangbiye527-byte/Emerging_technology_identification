import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
CODE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = CODE_DIR / "数据" / "Data_2016-2021new.csv"
OUT_DIR = Path(__file__).resolve().parent / "results_lstm_style"

FEATURES = [
    "Escore",
    "paper PageCount",
    "paper Publication ",
    "Cited Reference",
    "Times Cited",
    "Usage Count",
    "Funding Orgs",
    "WoS Categories",
    "Research Areas",
    "patent Publication",
    "CR",
    "CP",
    "DC",
    "MC",
    "IP",
    "NC",
    "AU",
    "AE",
    "PN",
]


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)


def normalize_like_lstm(values, train_split):
    mean = values[:train_split].mean(axis=0)
    std = values[:train_split].std(axis=0)
    std[std == 0] = 1
    return (values - mean) / std


def make_windows(data, targets, seq_len=3, stride=3):
    starts = np.arange(0, min(len(data) - seq_len + 1, len(targets)), stride)
    return np.stack([data[i : i + seq_len] for i in starts]), targets[starts].reshape(-1)


def load_lstm_style(path=DATA_FILE):
    df = pd.read_csv(path)
    values = df[FEATURES].to_numpy(dtype=float)
    train_split = int(0.849 * len(df))
    values = normalize_like_lstm(values, train_split)

    past, future = 3, 2
    start = past + future + 1
    train_data = values[:train_split]
    val_data = values[train_split:]
    y_train_base = values[start:train_split, 0]
    y_val_base = values[train_split + past + future :, 0]

    x_train, y_train = make_windows(train_data, y_train_base)
    x_test, y_test = make_windows(val_data, y_val_base)
    return x_train, x_test, y_train, y_test, np.arange(len(y_test))


def flatten(x):
    return x.reshape(len(x), -1)


def fit_ridge(train_x, train_y, test_x, alpha=1.0):
    x = np.c_[np.ones(len(train_x)), flatten(train_x)]
    xt = np.c_[np.ones(len(test_x)), flatten(test_x)]
    penalty = np.eye(x.shape[1]) * alpha
    penalty[0, 0] = 0
    coef = np.linalg.pinv(x.T @ x + penalty) @ x.T @ train_y
    return xt @ coef, [{"epoch": 0, "loss": "", "note": "not_applicable"}]


def try_random_forest(train_x, train_y, test_x, skipped):
    try:
        from sklearn.ensemble import RandomForestRegressor
    except Exception as e:
        skipped["RandomForest"] = f"{type(e).__name__}: {e}"
        return None
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=SEED)
    model.fit(flatten(train_x), train_y)
    return model.predict(flatten(test_x)), [{"epoch": 0, "loss": "", "note": "not_applicable"}]


def try_lightgbm(train_x, train_y, test_x, skipped):
    try:
        import lightgbm as lgb
    except Exception as e:
        skipped["LightGBM"] = f"{type(e).__name__}: {e}"
        return None
    model = lgb.LGBMRegressor(objective="regression", num_leaves=30, learning_rate=0.01, n_estimators=20, random_state=SEED)
    model.fit(flatten(train_x), train_y)
    return model.predict(flatten(test_x)), [{"epoch": 0, "loss": "", "note": "not_applicable"}]


def configure_torch(cpu, gpu):
    try:
        import torch
    except Exception as e:
        return None, None, f"{type(e).__name__}: {e}"
    if cpu:
        return torch, torch.device("cpu"), None
    if not torch.cuda.is_available():
        return torch, torch.device("cpu"), None
    torch.cuda.set_device(gpu)
    return torch, torch.device(f"cuda:{gpu}"), None


def try_torch_model(kind, train_x, train_y, test_x, skipped, device, epochs, verbose):
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as e:
        skipped[kind] = f"{type(e).__name__}: {e}"
        return None

    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)

    class RNNRegressor(nn.Module):
        def __init__(self, rnn_cls, n_features):
            super().__init__()
            self.rnn = rnn_cls(n_features, 32, batch_first=True)
            self.out = nn.Linear(32, 1)

        def forward(self, x):
            _, h = self.rnn(x)
            return self.out(h[0] if isinstance(h, tuple) else h[-1]).squeeze(-1)

    class TinyTransformerRegressor(nn.Module):
        def __init__(self, n_features):
            super().__init__()
            self.proj = nn.Linear(n_features, 32)
            layer = nn.TransformerEncoderLayer(d_model=32, nhead=2, dim_feedforward=64, dropout=0.1, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            self.out = nn.Linear(32, 1)

        def forward(self, x):
            return self.out(self.encoder(self.proj(x)).mean(dim=1)).squeeze(-1)

    if kind == "GRU":
        model = RNNRegressor(nn.GRU, train_x.shape[2])
    else:
        model = TinyTransformerRegressor(train_x.shape[2])
    model = model.to(device)

    loader = DataLoader(
        TensorDataset(torch.tensor(train_x, dtype=torch.float32), torch.tensor(train_y, dtype=torch.float32)),
        batch_size=14,
        shuffle=False,
    )
    x_test = torch.tensor(test_x, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    losses = []

    model.train()
    for epoch in range(epochs):
        epoch_losses = []
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        losses.append({"epoch": epoch + 1, "loss": float(np.mean(epoch_losses)), "note": ""})
        if verbose:
            print(f"{kind} epoch {epoch + 1:03d}/{epochs} loss={losses[-1]['loss']:.6f}")

    model.eval()
    with torch.no_grad():
        return model(x_test).detach().cpu().numpy(), losses


def regression_metrics(y_true, y_pred):
    y_true = np.ravel(y_true)
    y_pred = np.ravel(y_pred)
    err = y_true - y_pred
    mse = float(np.mean(err**2))
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(np.mean(np.abs(err))),
        "R2": 0.0 if denom == 0 else float(1 - np.sum(err**2) / denom),
    }


def save_model_outputs(out_dir, name, sample_id, y_true, y_pred, log_rows):
    model_dir = out_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)
    sample_id = np.ravel(sample_id)
    y_true = np.ravel(y_true)
    y_pred = np.ravel(y_pred)
    pd.DataFrame({"sample_id": sample_id, "y_true": y_true, "y_pred": y_pred}).to_csv(model_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(log_rows).to_csv(model_dir / "training_log.csv", index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    set_seed()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_x, test_x, train_y, test_y, sample_id = load_lstm_style()
    torch, device, torch_error = configure_torch(args.cpu, args.gpu)
    if torch_error:
        raise RuntimeError(torch_error)
    print(f"input shape train={train_x.shape}, test={test_x.shape}, device={device}")

    skipped = {}
    model_results = {
        "NaiveMean": (np.repeat(train_y.mean(), len(test_y)), [{"epoch": 0, "loss": "", "note": "not_applicable"}]),
        "Ridge": fit_ridge(train_x, train_y, test_x),
        "RandomForest": try_random_forest(train_x, train_y, test_x, skipped),
        "LightGBM": try_lightgbm(train_x, train_y, test_x, skipped),
        "GRU": try_torch_model("GRU", train_x, train_y, test_x, skipped, device, args.epochs, args.verbose),
        "TinyTransformer": try_torch_model("TinyTransformer", train_x, train_y, test_x, skipped, device, args.epochs, args.verbose),
    }

    preds = {"sample_id": sample_id, "y_true": test_y}
    for name, result in model_results.items():
        if result is None:
            continue
        pred, log_rows = result
        pred = np.ravel(pred)
        preds[name] = pred
        save_model_outputs(out_dir, name, sample_id, test_y, pred, log_rows)

    pd.DataFrame(preds).to_csv(out_dir / "model_predictions_with_truth.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        [{"model": name, **regression_metrics(test_y, pred)} for name, pred in preds.items() if name not in {"sample_id", "y_true"}]
    ).to_csv(out_dir / "regression_metrics.csv", index=False, encoding="utf-8-sig")
    (out_dir / "skipped_models.json").write_text(json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out_dir}")


def _self_check():
    x = np.arange(18).reshape(6, 3)
    y = np.arange(6)
    wx, wy = make_windows(x, y, seq_len=3, stride=3)
    assert wx.shape == (2, 3, 3)
    assert wy.tolist() == [0, 3]


if __name__ == "__main__":
    _self_check()
    main()
