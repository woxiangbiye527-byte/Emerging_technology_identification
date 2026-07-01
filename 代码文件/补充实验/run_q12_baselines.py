import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = CODE_DIR / "LightGBM" / "dataset" / "Data2016_2021_train.csv"
OUT_DIR = Path(__file__).resolve().parent / "results"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)


def load_data(path=DATA_FILE):
    df = pd.read_csv(path)
    y = df["Escore"].to_numpy(dtype=float)
    feature_df = df.drop(columns=["Escore"])
    feature_df = feature_df.loc[:, ~feature_df.columns.str.match(r"^Unnamed|^$")]
    feature_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    x_flat = feature_df[feature_cols].to_numpy(dtype=float)
    x_flat = np.nan_to_num(x_flat, nan=np.nanmean(x_flat))
    return x_flat, y, feature_cols


def split_like_source(x_flat, y, test_size=0.303):
    # ponytail: same source-table split as LightGBM.py, only seeded.
    n_test = max(1, int(round(len(y) * test_size)))
    order = np.random.default_rng(SEED).permutation(len(y))
    test_idx = order[:n_test]
    train_idx = order[n_test:]
    return x_flat[train_idx], x_flat[test_idx], y[train_idx], y[test_idx], test_idx


def to_year_sequence(x_flat):
    years = 3
    if x_flat.shape[1] % years:
        raise ValueError(f"Feature count {x_flat.shape[1]} is not divisible by {years}.")
    return x_flat.reshape(len(x_flat), years, x_flat.shape[1] // years)


def standardize(train_x, test_x):
    axis_data = train_x.reshape(-1, train_x.shape[-1]) if train_x.ndim == 3 else train_x
    mean = axis_data.mean(axis=0)
    std = axis_data.std(axis=0)
    std[std == 0] = 1
    return (train_x - mean) / std, (test_x - mean) / std


def predict_naive_last(train_y, n):
    return np.repeat(train_y[-1], n)


def predict_naive_mean(train_y, n):
    return np.repeat(train_y.mean(), n)


def flatten(x):
    return x.reshape(len(x), -1) if x.ndim == 3 else x


def fit_ridge(train_x, train_y, test_x, alpha=1.0):
    x = np.c_[np.ones(len(train_x)), flatten(train_x)]
    xt = np.c_[np.ones(len(test_x)), flatten(test_x)]
    penalty = np.eye(x.shape[1]) * alpha
    penalty[0, 0] = 0
    coef = np.linalg.pinv(x.T @ x + penalty) @ x.T @ train_y
    return xt @ coef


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
    model = lgb.LGBMRegressor(objective="regression", n_estimators=100, learning_rate=0.03, random_state=SEED)
    model.fit(flatten(train_x), train_y)
    return model.predict(flatten(test_x)), [{"epoch": 0, "loss": "", "note": "not_applicable"}]


def configure_torch(gpu):
    try:
        import torch
    except Exception as e:
        return None, None, f"{type(e).__name__}: {e}"
    if gpu is None:
        return torch, torch.device("cpu"), None

    if not torch.cuda.is_available():
        return torch, None, "No PyTorch CUDA GPU found. Use --cpu or install a CUDA-enabled PyTorch."
    if gpu >= torch.cuda.device_count():
        return torch, None, f"GPU {gpu} not found. Available CUDA devices: {torch.cuda.device_count()}."
    torch.cuda.set_device(gpu)
    return torch, torch.device(f"cuda:{gpu}"), None


def try_torch_model(kind, train_x, train_y, test_x, skipped, device, verbose=False):
    try:
        import torch
        from torch import nn
    except Exception as e:
        skipped[kind] = f"{type(e).__name__}: {e}"
        return None

    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)

    class GRURegressor(nn.Module):
        def __init__(self, n_features):
            super().__init__()
            self.gru = nn.GRU(n_features, 32, batch_first=True)
            self.out = nn.Linear(32, 1)

        def forward(self, x):
            _, h = self.gru(x)
            return self.out(h[-1]).squeeze(-1)

    class TinyTransformerRegressor(nn.Module):
        def __init__(self, n_features):
            super().__init__()
            self.proj = nn.Linear(n_features, 32)
            layer = nn.TransformerEncoderLayer(d_model=32, nhead=2, dim_feedforward=64, dropout=0.1, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            self.out = nn.Linear(32, 1)

        def forward(self, x):
            x = self.encoder(self.proj(x)).mean(dim=1)
            return self.out(x).squeeze(-1)

    model_cls = GRURegressor if kind == "GRU" else TinyTransformerRegressor
    model = model_cls(train_x.shape[2]).to(device)
    x_train = torch.tensor(train_x, dtype=torch.float32, device=device)
    y_train = torch.tensor(train_y, dtype=torch.float32, device=device)
    x_test = torch.tensor(test_x, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    model.train()
    losses = []
    for epoch in range(100):
        optimizer.zero_grad()
        loss = loss_fn(model(x_train), y_train)
        loss.backward()
        optimizer.step()
        losses.append({"epoch": epoch + 1, "loss": float(loss.item()), "note": ""})
        if verbose and (epoch + 1) % 10 == 0:
            print(f"{kind} epoch {epoch + 1:03d}/100 loss={loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        return model(x_test).detach().cpu().numpy(), losses


def save_model_outputs(out_dir, name, sample_id, y_true, y_pred, log_rows):
    model_dir = out_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_id": sample_id, "y_true": y_true, "y_pred": y_pred}).to_csv(
        model_dir / "predictions.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(log_rows).to_csv(model_dir / "training_log.csv", index=False, encoding="utf-8-sig")
    try:
        import matplotlib.pyplot as plt
        numeric = [row for row in log_rows if isinstance(row.get("loss"), float)]
        if numeric:
            plt.figure()
            plt.plot([r["epoch"] for r in numeric], [r["loss"] for r in numeric])
            plt.title(f"{name} Training Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.savefig(model_dir / "loss.png", dpi=200, bbox_inches="tight")
            plt.close()
    except Exception:
        pass


def regression_metrics(y_true, y_pred):
    err = y_true - y_pred
    mse = float(np.mean(err**2))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": mae,
        "R2": 0.0 if denom == 0 else float(1 - np.sum(err**2) / denom),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0, help="PyTorch CUDA GPU id for GRU/TinyTransformer.")
    parser.add_argument("--cpu", action="store_true", help="Force GRU/TinyTransformer onto CPU.")
    parser.add_argument("--verbose", action="store_true", help="Print GRU/TinyTransformer training loss every 10 epochs.")
    parser.add_argument("--output-dir", default=str(OUT_DIR), help="Directory for all result files.")
    args = parser.parse_args()

    set_seed()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x_flat, y, feature_cols = load_data()
    train_flat, test_flat, train_y, test_y, test_idx = split_like_source(x_flat, y)
    train_flat, test_flat = standardize(train_flat, test_flat)
    train_seq, test_seq = to_year_sequence(train_flat), to_year_sequence(test_flat)

    skipped = {}
    torch, torch_device, torch_error = configure_torch(None if args.cpu else args.gpu)
    if torch_error:
        raise RuntimeError(torch_error)
    print(f"PyTorch device for GRU/TinyTransformer: {torch_device}")

    preds = {"sample_id": test_idx, "y_true": test_y}
    model_results = {
        "NaiveMean": (predict_naive_mean(train_y, len(test_y)), [{"epoch": 0, "loss": "", "note": "not_applicable"}]),
        "Ridge": (fit_ridge(train_flat, train_y, test_flat), [{"epoch": 0, "loss": "", "note": "not_applicable"}]),
        "RandomForest": try_random_forest(train_flat, train_y, test_flat, skipped),
        "LightGBM": try_lightgbm(train_flat, train_y, test_flat, skipped),
        "GRU": try_torch_model("GRU", train_seq, train_y, test_seq, skipped, torch_device, args.verbose),
        "TinyTransformer": try_torch_model("TinyTransformer", train_seq, train_y, test_seq, skipped, torch_device, args.verbose),
    }

    for name, result in model_results.items():
        if result is not None:
            pred, log_rows = result
            preds[name] = pred
            save_model_outputs(out_dir, name, test_idx, test_y, pred, log_rows)

    pred_df = pd.DataFrame(preds)
    pred_file = out_dir / "model_predictions_with_truth.csv"
    metrics_file = out_dir / "regression_metrics.csv"
    log_file = out_dir / "skipped_models.json"
    pred_df.to_csv(pred_file, index=False, encoding="utf-8-sig")

    metric_rows = [
        {"model": name, **regression_metrics(test_y, pred)}
        for name, pred in preds.items()
        if name not in {"sample_id", "y_true"}
    ]
    pd.DataFrame(metric_rows).to_csv(metrics_file, index=False, encoding="utf-8-sig")
    log_file.write_text(json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"saved: {pred_file}")
    print(f"saved: {metrics_file}")
    if skipped:
        print(f"skipped: {skipped}")


def _self_check():
    y = np.array([1.0, 2.0, 3.0])
    assert regression_metrics(y, y)["RMSE"] == 0
    assert len(predict_naive_last(y, 2)) == 2


if __name__ == "__main__":
    _self_check()
    main()
