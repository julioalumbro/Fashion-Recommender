"""Hyperparameter tuning with Optuna, without touching the validation week.

Protocol:
  * Two tuning folds, scored on the two weeks just before the validation week. Each fold
    trains on the 4 weeks before its own scoring week, exactly like the real setup.
  * Every trial is judged on the average MAP@12 of both folds. One week's noise (~0.0004)
    is as large as the gains we look for, and averaging two weeks shrinks it.
  * Features are built once per week and cached; a trial only resamples negatives at its
    own rate, trains, and scores, so each trial takes about a minute.
  * The winning settings are retrained once on the usual 4 weeks and scored once on the
    validation week. That single number is the honest result.
"""

import json
import time
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import optuna
import polars as pl

from fashion_recommender import features as ft
from fashion_recommender import ranker
from fashion_recommender.config import PROCESSED_DIR, PROJECT_ROOT
from fashion_recommender.evaluation import map_at_k

TUNING_DIR = PROJECT_ROOT / "data" / "tuning"
FEATURE_CACHE = PROCESSED_DIR / "cache" / "features"


@dataclass(frozen=True)
class Fold:
    score_week: date
    train: list[tuple[int, pl.DataFrame]]      # (weeks before score_week, full features of hit lists)
    score: pl.DataFrame                        # every candidate of the scoring week, with features
    truth: dict[int, set[int]]                 # everything each customer bought that week


def fold_weeks(val_start: date, n_folds: int = 2) -> list[date]:
    """Scoring weeks for tuning, oldest first: the n weeks just before the validation week."""
    return [val_start - timedelta(days=7 * f) for f in range(n_folds, 0, -1)]


def _featured_week(transactions: pl.DataFrame, cutoff: date, articles: pl.DataFrame,
                   customer_info: pl.DataFrame, config: ranker.RankerConfig, *, hits_only: bool,
                   cache: bool) -> pl.DataFrame:
    """All candidates of one week with features, cached. ``hits_only`` keeps just the customer
    lists that contain a purchase, which is all training needs (see ranker.only_lists_with_a_hit)."""
    key = "_".join(f"{k}{v}" for k, v in sorted(config.candidates.quotas.items()))
    path = FEATURE_CACHE / f"{cutoff}_{key}_{'hits' if hits_only else 'all'}.parquet"
    if cache and path.exists():
        return pl.read_parquet(path)
    labeled = ranker.labeled_candidates(transactions, cutoff, articles, customer_info, config.candidates, cache)
    if hits_only:
        labeled = ranker.only_lists_with_a_hit(labeled)
    df = ft.build(transactions, cutoff, labeled, articles, customer_info)
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(path)
    return df


def load_folds(transactions: pl.DataFrame, val_start: date, articles: pl.DataFrame,
               customer_info: pl.DataFrame, config: ranker.RankerConfig, n_folds: int = 2,
               cache: bool = True) -> list[Fold]:
    folds = []
    for score_week in fold_weeks(val_start, n_folds):
        assert score_week + timedelta(days=7) <= val_start, "a tuning fold overlaps the validation week"
        t = time.perf_counter()
        train = [(w, _featured_week(transactions, score_week - timedelta(days=7 * w), articles, customer_info,
                                    config, hits_only=True, cache=cache))
                 for w in range(1, config.train_weeks + 1)]
        score = _featured_week(transactions, score_week, articles, customer_info, config,
                               hits_only=False, cache=cache).drop("label")
        truth_df = ranker.week_truth(transactions, score_week)
        truth = {c: set(items) for c, items in
                 truth_df.group_by("customer_idx").agg(pl.col("article_id")).iter_rows()}
        folds.append(Fold(score_week, train, score, truth))
        print(f"  fold scored on {score_week}: {sum(df.height for _, df in train):,} training rows "
              f"before sampling, {score.height:,} to score ({time.perf_counter() - t:.0f}s)")
    return folds


def fold_score(fold: Fold, config: ranker.RankerConfig) -> float:
    """Train on the fold's 4 weeks (negatives resampled at the config's rate), score its week."""
    weeks = [ranker.with_group(ranker.downsample_negatives(df, config.negative_rate,
                                                           config.seed + w), w)
             for w, df in fold.train]
    model = ranker.train(pl.concat(weeks, how="diagonal_relaxed").sort("group"), config)
    return map_at_k(fold.truth, ranker.recommend(model, fold.score))


def suggest(trial: optuna.Trial, base: ranker.RankerConfig) -> ranker.RankerConfig:
    """The search space. Ranges are wide but sensible; log scales where the effect is multiplicative."""
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 500, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "lambdarank_truncation_level": trial.suggest_int("lambdarank_truncation_level", 12, 60),
        # Categorical handling: does 'department' (hundreds of values) overfit?
        "cat_smooth": trial.suggest_float("cat_smooth", 1.0, 100.0, log=True),
        "min_data_per_group": trial.suggest_int("min_data_per_group", 10, 500, log=True),
    }
    return replace(
        base,
        negative_rate=trial.suggest_float("negative_rate", 0.05, 0.4, log=True),
        use_categoricals=trial.suggest_categorical("use_categoricals", [True, False]),
        lgb_params={**base.lgb_params, **params},
    )


def default_trial(base: ranker.RankerConfig) -> dict:
    """The current hand-picked settings, queued first so tuning has a reference score."""
    p = {**ranker.RankerConfig().lgb_params, **base.lgb_params}
    return {"learning_rate": p["learning_rate"], "n_estimators": p["n_estimators"],
            "num_leaves": p["num_leaves"], "min_child_samples": p["min_child_samples"],
            "reg_lambda": 1e-3, "colsample_bytree": p["colsample_bytree"], "subsample": p["subsample"],
            "lambdarank_truncation_level": 30, "cat_smooth": 10.0, "min_data_per_group": 100,
            "negative_rate": base.negative_rate, "use_categoricals": base.use_categoricals}


def run(folds: list[Fold], n_trials: int, base: ranker.RankerConfig, storage: Path | None = None,
        timeout_s: float | None = None, seed: int = 42, callbacks: list | None = None,
        lgb_overrides: dict | None = None) -> optuna.Study:
    """Optuna study maximizing mean MAP@12 over folds; resumable when ``storage`` is given.

    ``lgb_overrides`` pins LightGBM settings after sampling (tests use it to keep trials tiny).
    """
    if storage is not None:
        storage.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name="ranker", direction="maximize", load_if_exists=True,
        storage=f"sqlite:///{storage.as_posix()}" if storage else None,
        sampler=optuna.samplers.TPESampler(seed=seed),
        # Stop a trial after its first fold if it's below the median of earlier trials.
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8),
    )
    # A resumed session would restart the sampler's random stream and re-propose the first session's
    # trials (the first restart repeated a 30-minute trial). Offset the seed by the trials already run.
    study.sampler = optuna.samplers.TPESampler(seed=seed + len(study.trials))
    # A trial left RUNNING by an interrupted session will never finish: mark it failed.
    for stale in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.RUNNING]):
        study.tell(stale.number, state=optuna.trial.TrialState.FAIL)
    if not study.trials:
        study.enqueue_trial(default_trial(base))

    def objective(trial: optuna.Trial) -> float:
        config = suggest(trial, base)
        if lgb_overrides:
            config = replace(config, lgb_params={**config.lgb_params, **lgb_overrides})
        scores = []
        for step, fold in enumerate(folds):
            scores.append(fold_score(fold, config))
            trial.set_user_attr(f"map_{fold.score_week}", scores[-1])
            trial.report(sum(scores) / len(scores), step)
            if step < len(folds) - 1 and trial.should_prune():
                raise optuna.TrialPruned()
        return sum(scores) / len(scores)

    # Count only trials that produced a result (complete or pruned). Queued (the default one)
    # and failed/interrupted trials don't use up the budget, so a resumed study tops up to
    # n_trials and a fresh one runs exactly n_trials.
    finished = len(study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE,
                                                             optuna.trial.TrialState.PRUNED]))
    remaining = max(0, n_trials - finished)
    study.optimize(objective, n_trials=remaining, timeout=timeout_s, gc_after_trial=True, callbacks=callbacks)
    return study


def best_config(study: optuna.Study, base: ranker.RankerConfig) -> ranker.RankerConfig:
    return suggest(optuna.trial.FixedTrial(study.best_params), base)


def save_params(config: ranker.RankerConfig, study: optuna.Study, path: Path = ranker.TUNED_PARAMS) -> None:
    tuned_keys = set(study.best_params) - {"negative_rate", "use_categoricals"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "negative_rate": config.negative_rate,
        "use_categoricals": config.use_categoricals,
        "lgb_params": {k: v for k, v in config.lgb_params.items() if k in tuned_keys},
        "tuning_score_mean_map12": study.best_value,
        "trials": len(study.trials),
    }, indent=2) + "\n")
