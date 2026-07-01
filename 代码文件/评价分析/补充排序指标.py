import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "代码文件" / "补充实验" / "results" / "model_predictions_with_truth.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "ranking_metrics.csv"


def topk(values, k):
    k = min(k, len(values))
    return set(np.argsort(values)[::-1][:k])


def precision_recall_at_k(y_true, y_pred, k):
    true_top = topk(y_true, k)
    pred_top = topk(y_pred, k)
    hits = len(true_top & pred_top)
    return hits / len(pred_top), hits / len(true_top)


def dcg_at_k(relevance, order, k):
    scores = np.take(relevance, order[: min(k, len(order))])
    discounts = np.log2(np.arange(2, len(scores) + 2))
    return float(np.sum(scores / discounts))


def ndcg_at_k(y_true, y_pred, k):
    pred_order = np.argsort(y_pred)[::-1]
    ideal_order = np.argsort(y_true)[::-1]
    ideal = dcg_at_k(y_true, ideal_order, k)
    return 0.0 if ideal == 0 else dcg_at_k(y_true, pred_order, k) / ideal


def ranking_metrics(y_true, y_pred, ks):
    rows = {}
    for k in ks:
        precision, recall = precision_recall_at_k(y_true, y_pred, k)
        rows[f"NDCG@{k}"] = ndcg_at_k(y_true, y_pred, k)
        rows[f"Precision@{k}"] = precision
        rows[f"Recall@{k}"] = recall
    return rows


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    parser = argparse.ArgumentParser(description="Compute ranking metrics for reviewer question 11.")
    parser.add_argument("--input", default=DEFAULT_INPUT, type=Path)
    parser.add_argument("--true-col", default="y_true")
    parser.add_argument("--pred-cols", nargs="+", default=None)
    parser.add_argument("--ks", nargs="+", default=[5, 10], type=int)
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Input not found: {args.input}\n"
            "Run the model experiment first to create predictions_all_models.csv, "
            "or pass --input with a CSV containing y_true and prediction columns."
        )

    try:
        data = pd.read_csv(args.input, encoding=args.encoding)
    except UnicodeDecodeError:
        data = pd.read_csv(args.input, encoding="ANSI")

    meta_cols = {args.true_col, "topic_id", "target_year", "sample_id"}
    pred_cols = args.pred_cols or [c for c in data.columns if c not in meta_cols and pd.api.types.is_numeric_dtype(data[c])]
    if not pred_cols:
        raise ValueError("No prediction columns found. Pass --pred-cols model_col1 model_col2 ...")

    y_true = data[args.true_col].to_numpy(dtype=float)
    rows = []
    for col in pred_cols:
        y_pred = data[col].to_numpy(dtype=float)
        rows.append({"model": col, **ranking_metrics(y_true, y_pred, args.ks)})

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))
    print(f"saved: {args.output}")


def _self_check():
    y_true = np.array([5, 4, 3, 2, 1], dtype=float)
    perfect = np.array([5, 4, 3, 2, 1], dtype=float)
    reversed_pred = perfect[::-1]
    assert ranking_metrics(y_true, perfect, [3])["Precision@3"] == 1
    assert ranking_metrics(y_true, perfect, [3])["Recall@3"] == 1
    assert ranking_metrics(y_true, perfect, [5])["NDCG@5"] > ranking_metrics(y_true, reversed_pred, [5])["NDCG@5"]


if __name__ == "__main__":
    _self_check()
    main()
