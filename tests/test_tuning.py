import json
from datetime import date

import pytest

from fashion_recommender import candidates as cg
from fashion_recommender import ranker, tuning


@pytest.fixture
def base():
    return ranker.RankerConfig(
        train_weeks=1,
        candidates=cg.CandidateConfig({"repurchase": 5, "variants": 5, "bought_together": 5, "trending": 5}),
        # In-range values so the queued default trial is valid; trials are shrunk via lgb_overrides.
        lgb_params={"objective": "lambdarank", "n_estimators": 100, "min_child_samples": 10, "verbose": -1},
    )


def test_tuning_folds_never_reach_the_validation_week():
    val_start = date(2020, 9, 16)
    weeks = tuning.fold_weeks(val_start)
    assert weeks == [date(2020, 9, 2), date(2020, 9, 9)]
    assert all((val_start - w).days >= 7 for w in weeks)


def test_tuned_config_overrides_defaults(tmp_path):
    path = tmp_path / "params.json"
    path.write_text(json.dumps({"negative_rate": 0.1, "use_categoricals": False,
                                "lgb_params": {"num_leaves": 31, "learning_rate": 0.08}}))
    config = ranker.RankerConfig.tuned(path)
    assert config.negative_rate == 0.1 and config.use_categoricals is False
    assert config.lgb_params["num_leaves"] == 31
    assert config.lgb_params["objective"] == "lambdarank"           # untouched defaults survive
    assert ranker.RankerConfig.tuned(tmp_path / "missing.json") == ranker.RankerConfig()


def test_small_study_runs_end_to_end_and_saves_loadable_params(market, base, tmp_path):
    tx, articles, customers, val_start = market
    folds = tuning.load_folds(tx, val_start, articles, customers, base, cache=False)
    assert [f.score_week for f in folds] == tuning.fold_weeks(val_start)

    study = tuning.run(folds, n_trials=3, base=base,
                       lgb_overrides={"n_estimators": 5, "min_child_samples": 1, "min_data_in_bin": 1})

    assert len(study.trials) == 3
    assert 0.0 <= study.best_value <= 1.0
    out = tmp_path / "ranker_params.json"
    tuning.save_params(tuning.best_config(study, base), study, out)
    loaded = ranker.RankerConfig.tuned(out)
    assert loaded.negative_rate == study.best_params["negative_rate"]


def test_resumed_study_marks_interrupted_trials_failed_and_tops_up(market, base, tmp_path):
    import optuna

    tx, articles, customers, val_start = market
    folds = tuning.load_folds(tx, val_start, articles, customers, base, cache=False)
    tiny = {"n_estimators": 5, "min_child_samples": 1, "min_data_in_bin": 1}
    db = tmp_path / "study.db"

    tuning.run(folds, n_trials=2, base=base, storage=db, lgb_overrides=tiny)
    # Simulate a session killed mid-trial: a trial is left RUNNING forever.
    optuna.load_study(study_name="ranker", storage=f"sqlite:///{db.as_posix()}").ask()

    study = tuning.run(folds, n_trials=3, base=base, storage=db, lgb_overrides=tiny)
    states = [t.state for t in study.trials]
    assert states.count(optuna.trial.TrialState.FAIL) == 1
    finished = [s for s in states if s in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)]
    assert len(finished) == 3
    # The resumed session must not re-propose the first session's sampled trial.
    first_session, resumed = study.trials[1].params, study.trials[3].params
    assert first_session != resumed
