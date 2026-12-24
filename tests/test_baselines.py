from fashion_recommender.baselines import popular_items, predict_popular, predict_repurchase
from fashion_recommender.evaluation import map_at_k, time_split


def test_popular_items_uses_only_the_most_recent_week(transactions):
    train = time_split(transactions).train
    # Days 8-14: 300 bought 4x, 301 twice, 200/201/102 once each. Ties break by article id.
    assert popular_items(train, days=7, k=3) == [300, 301, 102]


def test_repurchase_puts_own_recent_items_first_then_pads_with_popular(transactions):
    train = time_split(transactions).train
    preds = predict_repurchase(train, customers=[1, 2, 99], weeks=1, k=4)   # window: days 8-14

    assert preds[1] == [102, 300, 301, 200]          # own day-10 purchase, then trending
    # (customer 1's day-1 and day-2 purchases fall outside the window)
    assert preds[2] == [201, 200, 300, 301]          # most recent first
    assert preds[99] == popular_items(train, k=4)    # unknown customer: popular only
    assert all(len(p) == len(set(p)) for p in preds.values())   # no duplicates


def test_every_customer_gets_k_distinct_items_when_enough_exist(transactions):
    train = time_split(transactions).train
    for preds in (predict_popular(train, [1, 2, 3], k=5), predict_repurchase(train, [1, 2, 3], k=5)):
        assert all(len(p) == 5 and len(set(p)) == 5 for p in preds.values())


def test_map_is_between_zero_and_one(transactions):
    split = time_split(transactions)
    customers = list(split.ground_truth)
    for preds in (predict_popular(split.train, customers), predict_repurchase(split.train, customers)):
        assert 0.0 <= map_at_k(split.ground_truth, preds) <= 1.0
