from datetime import date

import pytest

from fashion_recommender.evaluation import average_precision_at_k, map_at_k, recall_at_k, time_split


class TestAveragePrecision:
    def test_perfect_ranking_scores_one(self):
        assert average_precision_at_k({1, 2}, [1, 2, 3]) == 1.0

    def test_no_hits_scores_zero(self):
        assert average_precision_at_k({1}, [5, 6, 7]) == 0.0

    def test_rewards_higher_ranks(self):
        # Hit at rank 1 -> 1/1; hit at rank 3 -> 1/3.
        assert average_precision_at_k({9}, [9, 1, 2]) > average_precision_at_k({9}, [1, 2, 9])
        assert average_precision_at_k({9}, [1, 2, 9]) == pytest.approx(1 / 3)

    def test_worked_example(self):
        # Hits at ranks 1 and 3: (1/1 + 2/3) / min(2 actual, 12)
        assert average_precision_at_k({1, 2}, [1, 5, 2]) == pytest.approx((1 + 2 / 3) / 2)

    def test_duplicate_predictions_are_not_double_counted(self):
        assert average_precision_at_k({1, 2}, [1, 1, 1]) == pytest.approx(0.5)

    def test_only_top_k_counts(self):
        assert average_precision_at_k({13}, list(range(1, 14)), k=12) == 0.0

    def test_normalizes_by_k_when_customer_bought_many_items(self):
        bought = set(range(20))
        assert average_precision_at_k(bought, list(range(12)), k=12) == 1.0

    def test_empty_actual_scores_zero(self):
        assert average_precision_at_k(set(), [1, 2]) == 0.0


def test_map_counts_missing_customers_as_zero():
    truth = {1: {10}, 2: {20}}
    assert map_at_k(truth, {1: [10]}) == pytest.approx(0.5)


def test_recall_measures_share_of_purchases_found():
    truth = {1: {10, 11}, 2: {20, 21}}
    assert recall_at_k(truth, {1: [10, 11], 2: [99]}) == pytest.approx(0.5)


def test_time_split_never_leaks_validation_week_into_training(transactions):
    split = time_split(transactions)
    assert split.val_start == date(2020, 9, 15)
    assert split.train.get_column("t_dat").max() < split.val_start
    assert split.ground_truth == {1: {102, 300}, 2: {999}, 3: {300, 301}}
