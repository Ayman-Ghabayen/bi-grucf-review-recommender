"""Evaluation: MAE/RMSE and Top-K ranking with negative sampling.

Ranking protocol: leave-one-out with negative sampling (He et al., "Neural
Collaborative Filtering", 2017). Each user's candidate pool is their relevant
test items plus ``n_neg`` items they never interacted with. With small samples
most users have a single test item, so ranking only a user's own test items
would be trivially perfect for every model.

Text models need review text for a (user, item) pair the user never reviewed.
For negative items we use an item-side proxy: a training review of that item
written by another user.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def mae(y, p) -> float:
    return float(mean_absolute_error(y, p))


def rmse(y, p) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


def build_item_text_pool(train_records):
    pool = defaultdict(list)
    for r in train_records:
        if r["review"]:
            pool[r["item"]].append(r["review"])
    return pool


def item_proxy_text(item, item_text_pool, rng) -> str:
    texts = item_text_pool.get(item)
    return texts[int(rng.integers(0, len(texts)))] if texts else ""


def sample_negatives(user_history, item_catalog, n_neg, rng):
    """Sample up to ``n_neg`` distinct items the user never interacted with."""
    negatives, seen = [], set()
    for _ in range(n_neg * 30):
        if len(negatives) >= n_neg:
            break
        cand = item_catalog[int(rng.integers(0, len(item_catalog)))]
        if cand not in user_history and cand not in seen:
            negatives.append(cand)
            seen.add(cand)
    return negatives


def build_eval_candidates(train, val, test, threshold, n_neg, seed):
    """Candidate rows (user, item, review, is_relevant) for every user with a relevant test item."""
    rng = np.random.default_rng(seed)
    item_text_pool = build_item_text_pool(train)
    item_catalog = sorted({r["item"] for r in train + val + test})
    user_history = defaultdict(set)
    for r in train + val + test:
        user_history[r["user"]].add(r["item"])
    by_user_test = defaultdict(list)
    for r in test:
        by_user_test[r["user"]].append(r)

    candidates = []
    for user, rows in by_user_test.items():
        if not any(r["rating"] >= threshold for r in rows):
            continue
        for r in rows:
            candidates.append({"user": user, "item": r["item"], "review": r["review"],
                               "is_relevant": r["rating"] >= threshold})
        for item in sample_negatives(user_history[user], item_catalog, n_neg, rng):
            candidates.append({"user": user, "item": item,
                               "review": item_proxy_text(item, item_text_pool, rng),
                               "is_relevant": False})
    return candidates


def ranking_metrics(candidates, scores, k_values=(5, 10, 20), seed=0):
    """Precision@K, Recall@K and F1@K averaged over users.

    Candidates are shuffled first so tied scores break randomly instead of
    favouring the relevant items, which are inserted first.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(candidates))
    by_user = defaultdict(list)
    for i in order:
        c = candidates[i]
        by_user[c["user"]].append((c["item"], float(scores[i]), c["is_relevant"]))

    results = {}
    for k in k_values:
        ps, rs, f1s = [], [], []
        for rows in by_user.values():
            relevant = {item for item, _, is_rel in rows if is_rel}
            if not relevant:
                continue
            best = {}
            for item, score, _ in rows:
                if item not in best or score > best[item]:
                    best[item] = score
            top_k = sorted(best, key=best.get, reverse=True)[:k]
            hits = sum(1 for item in top_k if item in relevant)
            p, r = hits / k, hits / len(relevant)
            ps.append(p)
            rs.append(r)
            f1s.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
        results[k] = {
            "precision": float(np.mean(ps)) if ps else np.nan,
            "recall": float(np.mean(rs)) if rs else np.nan,
            "f1": float(np.mean(f1s)) if f1s else np.nan,
            "n_users": len(ps),
        }
    return results


def paired_tests(per_run: pd.DataFrame, metric="MAE", reference="Bi-GRUCF") -> pd.DataFrame:
    """Paired t-test of every model against ``reference``, per dataset, across runs."""
    from scipy.stats import ttest_rel

    rows = []
    for dataset, sub in per_run.groupby("Dataset"):
        ref = sub[sub.Method == reference].sort_values("Run")[metric].to_numpy()
        for method in sub.Method.unique():
            if method == reference:
                continue
            other = sub[sub.Method == method].sort_values("Run")[metric].to_numpy()
            if len(ref) == len(other) and len(ref) >= 2:
                t, p = ttest_rel(ref, other)
                rows.append({"Dataset": dataset, "Reference": reference, "Compared": method,
                             "metric": metric, "t": t, "p": p})
    return pd.DataFrame(rows)
