"""Command line: `uv run fashion-recommender {download,prepare,evaluate,candidates,rank,tune,batch,images,serve}`."""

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


def rank() -> None:
    """Train the LambdaRank model on 4 prior weeks and score it on the held-out week."""
    from fashion_recommender import ranker
    from fashion_recommender.config import PROJECT_ROOT

    started = time.perf_counter()
    transactions = data.load_transactions()
    articles, customer_info = data.load_articles(), data.load_customers()
    config = ranker.RankerConfig.tuned()
    source = f"tuned settings from {ranker.TUNED_PARAMS}" if ranker.TUNED_PARAMS.exists() else "default settings"
    print(f"Using {source}")

    print("Building validation candidates + features...")
    split, val = ranker.validation_frame(transactions, articles, customer_info, config)
    print(f"  {val.height:,} candidate rows for {len(split.ground_truth):,} customers")
    print(f"Building training set ({config.train_weeks} weeks, keeping {config.negative_rate:.0%} of negatives)...")
    train_df = ranker.build_training_set(transactions, split.val_start, articles, customer_info, config)

    customers = list(split.ground_truth)
    rows = [("Popular (last 7 days)", baselines.predict_popular(split.train, customers)),
            ("Repurchase + popular", baselines.predict_repurchase(split.train, customers))]

    t = time.perf_counter()
    model = ranker.train(train_df, config)
    print(f"Trained on {train_df.height:,} rows, {len(model.feature_name_)} features "
          f"({time.perf_counter() - t:.0f}s)\n")
    rows.append(("LightGBM ranker", ranker.recommend(model, val)))

    from fashion_recommender.candidates import oracle_map
    print(f"{'Model':<24} {'MAP@12':>8} {'Recall@12':>10}")
    for name, preds in rows:
        print(f"{name:<24} {map_at_k(split.ground_truth, preds):>8.5f} "
              f"{recall_at_k(split.ground_truth, preds):>10.4f}")
    print(f"{'(ceiling: perfect ranker)':<24} {oracle_map(split.ground_truth, val):>8.5f}")

    importance = sorted(zip(model.feature_name_, model.booster_.feature_importance("gain"), strict=True),
                        key=lambda x: -x[1])
    total = sum(g for _, g in importance)
    print("\nTop features by gain:")
    for name, gain in importance[:15]:
        print(f"  {name:<28} {gain / total:6.1%}")

    path = PROJECT_ROOT / "data" / "models" / "ranker.txt"
    ranker.save(model, path)
    print(f"\nSaved model to {path}. Done in {time.perf_counter() - started:.0f}s")


def keep_awake() -> None:
    """Ask Windows not to idle-sleep while this process runs (no settings change; ends with the process).

    Keeps the display on too: on Modern Standby laptops the system drops into standby once the screen
    turns off, and ES_SYSTEM_REQUIRED alone doesn't stop that (the first overnight run lost ~6 hours).
    Closing the lid still sleeps the machine.
    """
    import ctypes
    import sys

    if sys.platform == "win32":
        es_continuous, es_system_required, es_display_required = 0x80000000, 0x00000001, 0x00000002
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required | es_display_required)


def tune(n_trials: int, timeout_min: float) -> None:
    """Optuna search on two tuning weeks, then one final score on the untouched validation week."""
    import optuna

    keep_awake()

    from fashion_recommender import ranker, tuning
    from fashion_recommender.evaluation import time_split

    started = time.perf_counter()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    transactions = data.load_transactions()
    articles, customer_info = data.load_articles(), data.load_customers()
    base = ranker.RankerConfig()
    val_start = time_split(transactions).val_start

    print(f"Tuning folds scored on {', '.join(map(str, tuning.fold_weeks(val_start)))} "
          f"(validation week {val_start} is never used)")
    folds = tuning.load_folds(transactions, val_start, articles, customer_info, base)

    def progress(study, trial):
        state = "pruned" if trial.state == optuna.trial.TrialState.PRUNED else f"{trial.value:.5f}"
        print(f"  trial {trial.number:>3}: {state:>8}   best {study.best_value:.5f}   "
              f"({(time.perf_counter() - started) / 60:.0f} min)", flush=True)

    study = tuning.run(folds, n_trials, base, storage=tuning.TUNING_DIR / "optuna.db",
                       timeout_s=timeout_min * 60, callbacks=[progress])

    states = optuna.trial.TrialState
    complete = study.get_trials(states=[states.COMPLETE])
    pruned = study.get_trials(states=[states.PRUNED])
    reference = study.trials[0].value
    print(f"\n{len(complete)} complete trials, {len(pruned)} pruned")
    print(f"Tuning score (mean MAP@12 over 2 weeks): default {reference:.5f} -> best {study.best_value:.5f}")
    print("\nMost influential settings:")
    for name, weight in list(optuna.importance.get_param_importances(study).items())[:6]:
        print(f"  {name:<28} {weight:6.1%}")
    print("\nBest settings:")
    for name, value in study.best_params.items():
        print(f"  {name:<28} {value}")

    best = tuning.best_config(study, base)
    tuning.save_params(best, study)
    print(f"\nSaved to {ranker.TUNED_PARAMS}")

    print("\nFinal check: retrain with the best settings, score the validation week once...")
    split, val = ranker.validation_frame(transactions, articles, customer_info, best)
    model = ranker.train(ranker.build_training_set(transactions, val_start, articles, customer_info, best), best)
    preds = ranker.recommend(model, val)
    print(f"Validation MAP@12 (tuned): {map_at_k(split.ground_truth, preds):.5f}   "
          f"Recall@12: {recall_at_k(split.ground_truth, preds):.4f}")
    print(f"Done in {(time.perf_counter() - started) / 60:.0f} min")


def batch(chunk_size: int, n_demo: int) -> None:
    """Retrain on the latest weeks, precompute every customer's 12 picks, and write the serving database."""
    keep_awake()
    from fashion_recommender import batch as bt
    from fashion_recommender import ranker

    started = time.perf_counter()
    transactions = data.load_transactions()
    articles, customer_info = data.load_articles(), data.load_customers()
    config = ranker.RankerConfig.tuned()
    settings = "tuned" if ranker.TUNED_PARAMS.exists() else "default"
    print(f"Using {settings} settings")
    result = bt.run(transactions, articles, customer_info, config, chunk_size=chunk_size)
    demo = bt.pick_demo_customers(transactions, result.active, n_demo)
    print(f"Writing {bt.DB_PATH} ({result.personalized.height:,} ranked picks, {len(demo)} demo customers)...")
    t = time.perf_counter()
    bt.write(result, transactions, articles, customer_info, demo=demo,
             meta={"settings": settings, "n_estimators": str(config.lgb_params["n_estimators"])})
    print(f"  written in {time.perf_counter() - t:.0f}s, {bt.DB_PATH.stat().st_size / 1e6:,.0f} MB")
    print(f"Done in {(time.perf_counter() - started) / 60:.1f} min")


def fetch_images() -> None:
    """Thumbnails for every item a demo customer's page can show, from the full competition archive."""
    from fashion_recommender import images

    if not images.ARCHIVE.exists():
        print(f"Downloading the full competition archive (~29 GB) to {images.ARCHIVE}...")
    archive = images.download_archive()
    ids = images.demo_article_ids()
    extracted, absent = images.extract(ids, archive)
    print(f"{len(ids):,} photos needed: {extracted:,} extracted, {absent:,} not in the dataset "
          f"(shown as placeholders). Photos in {images.IMAGES_DIR}")


def serve(host: str, port: int) -> None:
    import uvicorn

    print(f"Open http://{host}:{port}")
    uvicorn.run("fashion_recommender.api:app", host=host, port=port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="fashion-recommender")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="Download the H&M CSVs from Kaggle (no images)")
    sub.add_parser("prepare", help="Convert raw CSVs to compact Parquet")
    sub.add_parser("evaluate", help="Score models on the held-out final week")
    sub.add_parser("candidates", help="Measure candidate recall per source and per size")
    sub.add_parser("rank", help="Train the LightGBM ranker and score it on the held-out week")
    tune_cmd = sub.add_parser("tune", help="Optuna search on two tuning weeks, then a final validation score")
    tune_cmd.add_argument("--trials", type=int, default=40)
    tune_cmd.add_argument("--timeout-min", type=float, default=120)
    batch_cmd = sub.add_parser("batch", help="Precompute next week's recommendations into SQLite for the API")
    batch_cmd.add_argument("--chunk-size", type=int, default=100_000, help="customers scored per chunk")
    batch_cmd.add_argument("--demo-customers", type=int, default=200, help="customers to fetch photos for")
    sub.add_parser("images", help="Photo thumbnails for the demo customers (downloads the ~29 GB archive once)")
    serve_cmd = sub.add_parser("serve", help="Run the API + demo page locally")
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.command == "download":
        data.download()
    elif args.command == "prepare":
        data.prepare()
    elif args.command == "evaluate":
        evaluate()
    elif args.command == "candidates":
        candidate_report()
    elif args.command == "rank":
        rank()
    elif args.command == "tune":
        tune(args.trials, args.timeout_min)
    elif args.command == "batch":
        batch(args.chunk_size, args.demo_customers)
    elif args.command == "images":
        fetch_images()
    elif args.command == "serve":
        serve(args.host, args.port)
