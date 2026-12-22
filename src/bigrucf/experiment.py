"""Train and evaluate every model with the same split, seed and hyperparameters."""
from __future__ import annotations

import os
import random

import numpy as np
import pandas as pd
import tensorflow as tf

from . import data as D
from .baselines import MatrixFactorModel, review_w2v_vectors, train_word2vec
from .config import CF_MODELS, Config
from .evaluation import build_eval_candidates, mae, ranking_metrics, rmse
from .models import build_bigru, build_cnn, build_lstm, build_w2v_head

TEXT_BUILDERS = {"Bi-GRUCF": build_bigru, "RNN_LSTM": build_lstm, "CNN": build_cnn}


def _fit_text_model(name, train, val, test, vocab, cfg: Config, seed, embedding_matrix=None):
    w2v = None
    if name == "Word2Vec":
        w2v = train_word2vec(train, cfg.embed_dim, seed)
        Xtr, Xv, Xte = (review_w2v_vectors([r["review"] for r in s], w2v, cfg.embed_dim)
                        for s in (train, val, test))
        ytr = np.asarray([r["rating"] for r in train], dtype=np.float32)
        yv = np.asarray([r["rating"] for r in val], dtype=np.float32)
        model = build_w2v_head(cfg.embed_dim)
    elif name in TEXT_BUILDERS:
        Xtr, ytr = D.vectorize_text(train, vocab, cfg.max_len)
        Xv, yv = D.vectorize_text(val, vocab, cfg.max_len)
        Xte, _ = D.vectorize_text(test, vocab, cfg.max_len)
        model = TEXT_BUILDERS[name](len(vocab), cfg, embedding_matrix=embedding_matrix)
    else:
        raise ValueError(f"Unknown model: {name}")
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.patience,
                                            restore_best_weights=True)
    model.fit(Xtr, ytr, validation_data=(Xv, yv), epochs=cfg.epochs,
              batch_size=cfg.batch_size, callbacks=[stop], verbose=0)
    return model.predict(Xte, batch_size=cfg.batch_size, verbose=0).ravel(), model, w2v


def _score_candidates(name, model, candidates, cfg: Config, vocab=None, idmap=None, w2v=None):
    if name in CF_MODELS:
        users = np.array([idmap.user2id.get(c["user"], -1) for c in candidates], dtype=np.int32)
        items = np.array([idmap.item2id.get(c["item"], -1) for c in candidates], dtype=np.int32)
        return model.predict(users, items)
    if name == "Word2Vec":
        X = review_w2v_vectors([c["review"] for c in candidates], w2v, cfg.embed_dim)
    else:
        X = np.stack([vocab.encode(D.tokenize(c["review"]), cfg.max_len) for c in candidates])
    return model.predict(X, batch_size=256, verbose=0).ravel()


def run_one(records, name, seed, cfg: Config, glove=None) -> dict:
    """One model, one seed: train on 80 %, early-stop on 10 %, report on the held-out 10 %."""
    tf.keras.utils.set_random_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    train, val, test = D.split_records(records, seed)
    vocab = D.Vocabulary(cfg.vocab_size).fit(D.tokenize(r["review"]) for r in train)
    idmap = D.IdMap().fit(train)
    candidates = build_eval_candidates(train, val, test, cfg.relevance_threshold, cfg.n_negatives, seed)
    y_test = np.array([r["rating"] for r in test], dtype=float)

    w2v = None
    if name in CF_MODELS:
        model = MatrixFactorModel(len(idmap.user2id), len(idmap.item2id), cfg.cf_factors,
                                  nonnegative=(name == "NMFRS"), seed=seed, lr=cfg.cf_lr)
        Utr, Itr, ytr = idmap.encode(train)
        model.fit(Utr, Itr, ytr, epochs=cfg.cf_epochs)
        Ute, Ite, _ = idmap.encode(test)
        pred = model.predict(Ute, Ite)
    else:
        matrix = (D.build_embedding_matrix(glove, vocab, cfg.embed_dim)
                  if glove is not None and name != "Word2Vec" else None)
        pred, model, w2v = _fit_text_model(name, train, val, test, vocab, cfg, seed, matrix)

    out = {"MAE": mae(y_test, pred), "RMSE": rmse(y_test, pred)}
    scores = _score_candidates(name, model, candidates, cfg, vocab=vocab, idmap=idmap, w2v=w2v)
    for k, values in ranking_metrics(candidates, scores, cfg.k_values).items():
        for metric in ("precision", "recall", "f1"):
            out[f"{metric}@{k}"] = values[metric]
    return out


def result_columns(cfg: Config):
    return (["Dataset", "Run", "Method", "MAE", "RMSE"]
            + [f"{m}@{k}" for k in cfg.k_values for m in ("precision", "recall", "f1")])


def run_experiments(datasets: dict[str, list[dict]], cfg: Config, glove=None) -> pd.DataFrame:
    """Run every (dataset, run, model) and append each result to a CSV as soon as it finishes.

    Combinations already in the CSV are skipped, so an interrupted run resumes.
    """
    os.makedirs(cfg.output_dir, exist_ok=True)
    csv_path = os.path.join(cfg.output_dir, "all_per_run_results.csv")
    done = set()
    if os.path.exists(csv_path):
        prev = pd.read_csv(csv_path)
        done = set(zip(prev["Dataset"], prev["Run"], prev["Method"]))
    columns = result_columns(cfg)

    for dataset, records in datasets.items():
        print(f"\n{dataset}: {len(records):,} interactions")
        for run in range(cfg.n_runs):
            seed = cfg.seed_base + run
            for name in cfg.models:
                if (dataset, run + 1, name) in done:
                    continue
                row = run_one(records, name, seed, cfg, glove)
                row.update({"Dataset": dataset, "Run": run + 1, "Method": name})
                pd.DataFrame([row])[columns].to_csv(csv_path, mode="a", index=False,
                                                    header=not os.path.exists(csv_path))
                done.add((dataset, run + 1, name))
                print(f"  run {run + 1} {name:10s} MAE={row['MAE']:.4f} RMSE={row['RMSE']:.4f}")
    return pd.read_csv(csv_path)


def summarize(per_run: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Mean and standard deviation of every metric, per dataset and model."""
    metrics = result_columns(cfg)[3:]
    return per_run.groupby(["Dataset", "Method"])[metrics].agg(["mean", "std"]).reset_index()
