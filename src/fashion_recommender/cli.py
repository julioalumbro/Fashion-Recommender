"""Command line: `uv run fashion-recommender {download,prepare,evaluate,candidates}`."""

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


def candidate_report() -> None:
    """How much of next week's purchases each source finds, alone and combined, and at what size."""
    from fashion_recommender import candidates as cg

    started = time.perf_counter()
    transactions = data.load_transactions()
    articles, customer_info = data.load_articles(), data.load_customers()
    split = time_split(transactions)
    customers = list(split.ground_truth)
    truth = cg.ground_truth_frame(split.ground_truth)
    config = cg.CandidateConfig()
    srcs = cg.sources(transactions, split.val_start, customers, articles, customer_info)
    print(f"Cutoff {split.val_start}; {len(customers):,} customers; {truth.height:,} purchases to find\n")

    print(f"{'Source':<16} {'quota':>5} {'avg/cust':>8} {'recall':>7} {'cum. recall':>11} "
          f"{'cum. avg':>8} {'secs':>6}")
    per_source: dict[str, object] = {}
    for name, quota in config.quotas.items():
        t = time.perf_counter()
        df = srcs[name](quota)
        secs = time.perf_counter() - t
        per_source[name] = df
        combined = cg.combine(per_source)
        print(f"{name:<16} {quota:>5} {df.height / len(customers):>8.1f} "
              f"{cg.candidate_recall(truth, df):>7.4f} {cg.candidate_recall(truth, combined):>11.4f} "
              f"{combined.height / len(customers):>8.1f} {secs:>6.1f}")
    print(f"\nCeiling for the ranker (oracle MAP@12): {cg.oracle_map(split.ground_truth, combined):.4f}\n")

    print(f"{'Size':<8} {'avg/cust':>8} {'recall':>7} {'oracle MAP@12':>13}")
    for factor in (0.5, 1.0, 2.0):
        sized = cg.generate(transactions, split.val_start, customers, articles, customer_info,
                            config.scaled(factor))
        print(f"x{factor:<7} {sized.height / len(customers):>8.1f} {cg.candidate_recall(truth, sized):>7.4f} "
              f"{cg.oracle_map(split.ground_truth, sized):>13.4f}")
    print(f"\nDone in {time.perf_counter() - started:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser(prog="fashion-recommender")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="Download the H&M CSVs from Kaggle (no images)")
    sub.add_parser("prepare", help="Convert raw CSVs to compact Parquet")
    sub.add_parser("evaluate", help="Score models on the held-out final week")
    sub.add_parser("candidates", help="Measure candidate recall per source and per size")
    args = parser.parse_args()

    if args.command == "download":
        data.download()
    elif args.command == "prepare":
        data.prepare()
    elif args.command == "evaluate":
        evaluate()
    elif args.command == "candidates":
        candidate_report()
