"""Rating-only matrix factorization baselines (SVD, NMFRS) and Word2Vec features."""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers

from .data import tokenize


def build_mf_model(n_users, n_items, k=20, nonnegative=False, reg=0.02, lr=0.01) -> Model:
    """Biased matrix factorization trained with mini-batch Adam.

    ``nonnegative=True`` gives NMFRS (softplus-constrained latent factors).
    """
    l2 = tf.keras.regularizers.l2(reg)
    u_in = layers.Input(shape=(1,), dtype="int32")
    i_in = layers.Input(shape=(1,), dtype="int32")
    P = layers.Embedding(n_users, k, embeddings_regularizer=l2)(u_in)
    Q = layers.Embedding(n_items, k, embeddings_regularizer=l2)(i_in)
    if nonnegative:
        P = layers.Activation("softplus")(P)
        Q = layers.Activation("softplus")(Q)
    dot = layers.Flatten()(layers.Dot(axes=-1)([P, Q]))
    bu = layers.Flatten()(layers.Embedding(n_users, 1, embeddings_regularizer=l2)(u_in))
    bi = layers.Flatten()(layers.Embedding(n_items, 1, embeddings_regularizer=l2)(i_in))
    model = Model([u_in, i_in], layers.Add()([dot, bu, bi]), name="NMFRS" if nonnegative else "SVD")
    model.compile(tf.keras.optimizers.Adam(lr, clipnorm=1.0), loss="mse")
    return model


class MatrixFactorModel:
    """Fits on ratings centred on the global mean; unknown users or items fall back to it."""

    def __init__(self, n_users, n_items, k=20, nonnegative=False, seed=42, lr=0.01):
        tf.keras.utils.set_random_seed(seed)
        self.mu = 3.5
        self.model = build_mf_model(max(n_users, 1), max(n_items, 1), k=k, nonnegative=nonnegative, lr=lr)

    def fit(self, users, items, ratings, epochs=30):
        known = (users >= 0) & (items >= 0)
        users, items, ratings = users[known], items[known], ratings[known]
        if len(ratings) == 0:
            return self
        self.mu = float(np.mean(ratings))
        self.model.fit([users, items], ratings - self.mu, epochs=epochs, batch_size=4096, verbose=0)
        return self

    def predict(self, users, items):
        out = np.full(len(users), self.mu, dtype=float)
        known = (users >= 0) & (items >= 0)
        if known.any():
            preds = self.model.predict([users[known], items[known]], batch_size=4096, verbose=0).ravel()
            out[known] = self.mu + preds
        return np.clip(out, 1, 5)


def train_word2vec(train_records, vector_size=300, seed=42):
    """Skip-gram Word2Vec fitted on training reviews only."""
    from gensim.models import Word2Vec

    sentences = [tokenize(r["review"]) for r in train_records]
    return Word2Vec(sentences=sentences, vector_size=vector_size, window=5, min_count=2,
                    workers=1, sg=1, negative=5, epochs=10, seed=seed)


def review_w2v_vectors(texts, w2v, dim):
    """Mean Word2Vec vector of each review text (zeros if no word is known)."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        vecs = [w2v.wv[t] for t in tokenize(text) if t in w2v.wv]
        if vecs:
            out[i] = np.mean(vecs, axis=0)
    return out
