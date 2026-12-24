"""Command line: `uv run fashion-recommender {download,prepare,evaluate}`."""

import argparse
import time

from fashion_recommender import baselines, data
from fashion_recommender.evaluation import map_at_k, recall_at_k, time_split


def evaluate() -> None:
    started = time.perf_counter()
    split = time_split(data.load_transactions())
    customers = list(split.ground_truth)
    print(f"Train: {split.train.height:,} purchases before {split.val_start}; "
          f"validation: {len(customers):,} customers who bought something that week\n")

    models = {
        "Popular (last 7 days)": lambda: baselines.predict_popular(split.train, customers),
        "Repurchase + popular": lambda: baselines.predict_repurchase(split.train, customers),
    }
    print(f"{'Model':<24} {'MAP@12':>8} {'Recall@12':>10}")
    for name, predict in models.items():
        predictions = predict()
        print(f"{name:<24} {map_at_k(split.ground_truth, predictions):>8.5f} "
              f"{recall_at_k(split.ground_truth, predictions):>10.4f}")
    print(f"\nDone in {time.perf_counter() - started:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(prog="fashion-recommender")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="Download the H&M CSVs from Kaggle (no images)")
    sub.add_parser("prepare", help="Convert raw CSVs to compact Parquet")
    sub.add_parser("evaluate", help="Score models on the held-out final week")
    args = parser.parse_args()

    if args.command == "download":
        data.download()
    elif args.command == "prepare":
        data.prepare()
    elif args.command == "evaluate":
        evaluate()
