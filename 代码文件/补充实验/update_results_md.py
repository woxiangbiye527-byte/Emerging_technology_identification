from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "代码文件" / "补充实验"
WIDE_DIR = BASE / "run_outputs" / "q12_0701"
LSTM_STYLE_DIR = BASE / "run_outputs" / "q12_lstm_style_0701"
LSTM_DIR = ROOT / "代码文件" / "LSTM" / "run_outputs" / "lstm_with_ranking_same_standard_0701"
OUT = BASE / "结果对比.md"

LSTM_REG = {"model": "LSTM 原文表4.9", "MSE": 0.5024, "RMSE": 0.7088, "MAE": 0.3021, "R2": 0.3916}


def ranking_from_predictions(path):
    data = pd.read_csv(path)
    y = data["y_true"].to_numpy(float)
    rel = y - y.min()
    rows = []
    for model in [c for c in data.columns if c not in {"sample_id", "y_true"}]:
        score = data[model].to_numpy(float)
        row = {"model": model}
        for k in (5, 10):
            pred_top = np.argsort(score)[::-1][:k]
            true_top = np.argsort(y)[::-1][:k]
            discounts = 1 / np.log2(np.arange(2, k + 2))
            dcg = float(np.sum(rel[pred_top] * discounts))
            idcg = float(np.sum(np.sort(rel)[::-1][:k] * discounts))
            hit = len(set(pred_top) & set(true_top))
            row[f"NDCG@{k}"] = 0.0 if idcg == 0 else dcg / idcg
            row[f"Precision@{k}"] = hit / k
            row[f"Recall@{k}"] = hit / k
        rows.append(row)
    return pd.DataFrame(rows)


def lstm_ranking_row():
    raw = pd.read_csv(LSTM_DIR / "ranking_metrics.csv")
    row = {"model": "LSTM 同标准排序"}
    for _, r in raw.iterrows():
        k = int(r["K"])
        row[f"NDCG@{k}"] = float(r["NDCG"])
        row[f"Precision@{k}"] = float(r["Precision"])
        row[f"Recall@{k}"] = float(r["Recall"])
    return row


def fmt_reg(df):
    lows = {c: df[c].min() for c in ["MSE", "RMSE", "MAE"]}
    high = df["R2"].max()
    lines = ["| Model | MSE | RMSE | MAE | R2 |", "|---|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        vals = []
        for c in ["MSE", "RMSE", "MAE"]:
            s = f"{r[c]:.6f}"
            vals.append(f"**{s}**" if abs(r[c] - lows[c]) < 1e-12 else s)
        s = f"{r['R2']:.6f}"
        vals.append(f"**{s}**" if abs(r["R2"] - high) < 1e-12 else s)
        lines.append(f"| {r['model']} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def fmt_rank(df):
    cols = ["NDCG@5", "Precision@5", "Recall@5", "NDCG@10", "Precision@10", "Recall@10"]
    best = {c: df[c].max() for c in cols}
    lines = [
        "| Model | NDCG@5 | Precision@5 | Recall@5 | NDCG@10 | Precision@10 | Recall@10 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            s = f"{r[c]:.6f}"
            vals.append(f"**{s}**" if abs(r[c] - best[c]) < 1e-12 else s)
        lines.append(f"| {r['model']} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main():
    wide_reg = pd.concat([pd.DataFrame([LSTM_REG]), pd.read_csv(WIDE_DIR / "regression_metrics.csv")], ignore_index=True)
    style_reg = pd.concat([pd.DataFrame([LSTM_REG]), pd.read_csv(LSTM_STYLE_DIR / "regression_metrics.csv")], ignore_index=True)

    wide_rank = pd.concat(
        [pd.DataFrame([lstm_ranking_row()]), ranking_from_predictions(WIDE_DIR / "model_predictions_with_truth.csv")],
        ignore_index=True,
    )
    style_rank = pd.concat(
        [pd.DataFrame([lstm_ranking_row()]), ranking_from_predictions(LSTM_STYLE_DIR / "model_predictions_with_truth.csv")],
        ignore_index=True,
    )
    ranking_from_predictions(LSTM_STYLE_DIR / "model_predictions_with_truth.csv").to_csv(
        LSTM_STYLE_DIR / "ranking_metrics.csv", index=False, encoding="utf-8-sig"
    )

    OUT.write_text(
        f"""# 问题 11-12 补充实验结果对比

## 数据来源说明

本文档由 `update_results_md.py` 自动生成。两个输入文件版本分别整理为四张表：

1. 宽表版本回归指标：`{WIDE_DIR / 'regression_metrics.csv'}`
2. 宽表版本排序指标：由 `{WIDE_DIR / 'model_predictions_with_truth.csv'}` 重新计算
3. LSTM 风格长表版本回归指标：`{LSTM_STYLE_DIR / 'regression_metrics.csv'}`
4. LSTM 风格长表版本排序指标：由 `{LSTM_STYLE_DIR / 'model_predictions_with_truth.csv'}` 重新计算

LSTM 的回归指标统一引用原文表 4.9；LSTM 的排序指标来自同标准 PyTorch 副本 `{LSTM_DIR / 'ranking_metrics.csv'}`，在两个版本表中保持一致。

## 一、宽表版本结果

输入文件：`Data2016_2021_train.csv`。

### 1.1 宽表版本回归指标

{fmt_reg(wide_reg)}

### 1.2 宽表版本排序指标

{fmt_rank(wide_rank)}

## 二、LSTM 风格长表版本结果

输入文件：`Data_2016-2021new.csv`。补充基线参照原 LSTM 的 19 个特征、`split_fraction=0.849`、`past=3`、`future=2`、`epochs=4`、`batch_size=14` 和标准化方式。

### 2.1 LSTM 风格长表版本回归指标

{fmt_reg(style_reg)}

### 2.2 LSTM 风格长表版本排序指标

{fmt_rank(style_rank)}

## 简要分析

宽表版本中，GRU 的回归指标最好，但该版本使用 LightGBM 派生宽表和随机切分，不能直接与原 LSTM 主实验公平比较。

LSTM 风格长表版本更接近原实验设置。该版本下，LSTM 原文回归指标仍优于补充基线；排序指标中 TinyTransformer 的 NDCG@5 和 NDCG@10 最高，说明它在当前 Top-K 排序上更能抓住高相关样本。由于样本量很小，排序指标应作为补充证据，不宜过度解释。
""",
        encoding="utf-8-sig",
    )
    print(f"updated: {OUT}")


if __name__ == "__main__":
    main()
