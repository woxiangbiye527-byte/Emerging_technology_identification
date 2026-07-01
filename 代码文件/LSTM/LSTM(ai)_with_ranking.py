import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "代码文件" / "数据" / "Data_2016-2021new.csv"
OUT_DIR = Path(__file__).resolve().parent / "run_outputs" / "lstm_with_ranking"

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


def normalize(values, train_split):
    mean = values[:train_split].mean(axis=0)
    std = values[:train_split].std(axis=0)
    std[std == 0] = 1
    return (values - mean) / std


def make_windows(data, targets, seq_len=3, stride=3):
    starts = np.arange(0, min(len(data) - seq_len + 1, len(targets)), stride)
    return np.stack([data[i : i + seq_len] for i in starts]), targets[starts].reshape(-1)


def load_data():
    df = pd.read_csv(DATA_FILE)
    values = df[FEATURES].to_numpy(dtype=float)
    train_split = int(0.849 * len(df))
    values = normalize(values, train_split)

    past, future = 3, 2
    start = past + future + 1
    train_x, train_y = make_windows(values[:train_split], values[start:train_split, 0])
    test_x, test_y = make_windows(values[train_split:], values[train_split + past + future :, 0])
    return train_x, train_y, test_x, test_y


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


def ranking_metrics(y_true, y_score):
    y_true = np.ravel(y_true)
    y_score = np.ravel(y_score)
    rel = y_true - y_true.min()
    rows = []
    for k in (5, 10):
        k = min(k, len(y_true))
        pred_top = np.argsort(y_score)[::-1][:k]
        true_top = np.argsort(y_true)[::-1][:k]
        discounts = 1 / np.log2(np.arange(2, k + 2))
        dcg = float(np.sum(rel[pred_top] * discounts))
        idcg = float(np.sum(np.sort(rel)[::-1][:k] * discounts))
        hit = len(set(pred_top) & set(true_top))
        rows.append({"K": k, "NDCG": 0.0 if idcg == 0 else dcg / idcg, "Precision": hit / k, "Recall": hit / k})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    set_seed()
    torch.manual_seed(SEED)
    if torch.cuda.is_available() and not args.cpu:
        torch.cuda.set_device(args.gpu)
        torch.cuda.manual_seed_all(SEED)
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    train_x, train_y, test_x, test_y = load_data()
    loader = DataLoader(
        TensorDataset(torch.tensor(train_x, dtype=torch.float32), torch.tensor(train_y, dtype=torch.float32)),
        batch_size=14,
        shuffle=False,
    )

    class LSTMRegressor(nn.Module):
        def __init__(self, n_features):
            super().__init__()
            self.lstm = nn.LSTM(n_features, 32, batch_first=True)
            self.out = nn.Linear(32, 1)

        def forward(self, x):
            _, (h, _) = self.lstm(x)
            return self.out(h[-1]).squeeze(-1)

    model = LSTMRegressor(train_x.shape[2]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    losses = []

    model.train()
    for epoch in range(4):
        epoch_losses = []
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        losses.append({"epoch": epoch + 1, "loss": float(np.mean(epoch_losses))})
        if args.verbose:
            print(f"LSTM epoch {epoch + 1:03d}/4 loss={losses[-1]['loss']:.6f}")

    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(test_x, dtype=torch.float32, device=device)).cpu().numpy()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_id": np.arange(len(test_y)), "y_true": test_y, "y_pred": pred}).to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"model": "LSTM", **regression_metrics(test_y, pred)}]).to_csv(out_dir / "regression_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ranking_metrics(test_y, pred)).to_csv(out_dir / "ranking_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(losses).to_csv(out_dir / "training_log.csv", index=False, encoding="utf-8-sig")
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "input": str(DATA_FILE),
                "features": FEATURES,
                "split_fraction": 0.849,
                "past": 3,
                "future": 2,
                "batch_size": 14,
                "epochs": 4,
                "learning_rate": 0.001,
                "device": str(device),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved: {out_dir}")


if __name__ == "__main__":
    main()
