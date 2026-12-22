import numpy as np

from bigrucf.evaluation import build_eval_candidates, mae, ranking_metrics, rmse, sample_negatives


def test_rating_metrics():
    assert mae([1, 2, 3], [1, 2, 4]) == 1 / 3
    assert np.isclose(rmse([1, 2], [2, 4]), np.sqrt(2.5))


def test_sample_negatives_are_unique_and_unseen():
    rng = np.random.default_rng(0)
    negs = sample_negatives({"a", "b"}, ["a", "b", "c", "d", "e"], 3, rng)
    assert len(negs) == 3 and len(set(negs)) == 3
    assert not set(negs) & {"a", "b"}


def test_candidates_contain_relevant_items_and_negatives():
    train = [{"user": "u", "item": f"i{j}", "rating": 3.0, "review": "ok"} for j in range(20)]
    test = [{"user": "u", "item": "t", "rating": 5.0, "review": "great"}]
    cands = build_eval_candidates(train, [], test, threshold=4.0, n_neg=5, seed=0)
    assert sum(c["is_relevant"] for c in cands) == 1
    assert len(cands) == 1  # every catalogue item is already in this user's history


def test_perfect_ranker_scores_full_recall():
    cands = [{"user": "u", "item": "pos", "is_relevant": True}] + \
            [{"user": "u", "item": f"n{j}", "is_relevant": False} for j in range(9)]
    scores = [1.0] + [0.0] * 9
    out = ranking_metrics(cands, scores, k_values=(1, 5))
    assert out[1]["recall"] == 1.0 and out[1]["precision"] == 1.0
    assert out[5]["precision"] == 0.2


def test_tied_scores_do_not_favour_relevant_items():
    recalls = []
    for seed in range(200):
        cands = [{"user": "u", "item": "pos", "is_relevant": True}] + \
                [{"user": "u", "item": f"n{j}", "is_relevant": False} for j in range(9)]
        recalls.append(ranking_metrics(cands, [0.5] * 10, k_values=(1,), seed=seed)[1]["recall"])
    assert 0.02 < np.mean(recalls) < 0.25  # about 1 in 10 by chance
