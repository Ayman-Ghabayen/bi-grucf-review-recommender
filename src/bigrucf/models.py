"""Bi-GRUCF and the neural review-text baselines (LSTM, CNN, Word2Vec head)."""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Model, layers

from .config import Config


class AdditiveAttention(layers.Layer):
    """Additive (Bahdanau-style) attention over time steps, respecting the padding mask."""

    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.W = layers.Dense(units, activation="tanh")
        self.v = layers.Dense(1)
        self.supports_masking = True

    def call(self, x, mask=None):
        scores = tf.squeeze(self.v(self.W(x)), axis=-1)
        if mask is not None:
            mask = tf.cast(mask, tf.bool)
            scores = tf.where(mask, scores, tf.fill(tf.shape(scores), tf.constant(-1e9, dtype=scores.dtype)))
        weights = tf.nn.softmax(scores, axis=-1)
        return tf.reduce_sum(x * tf.expand_dims(weights, -1), axis=1)


class MaskedGlobalPooling(layers.Layer):
    """Global max and average pooling that ignore padded time steps.

    Keras' built-in global pooling layers drop the mask, so padding would pull
    the average towards zero for short reviews.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True

    def call(self, x, mask=None):
        if mask is None:
            return tf.reduce_max(x, axis=1), tf.reduce_mean(x, axis=1)
        mask = tf.cast(mask, x.dtype)
        mask_exp = tf.expand_dims(mask, -1)
        neg_inf = tf.fill(tf.shape(x), x.dtype.min)
        max_pool = tf.reduce_max(tf.where(tf.cast(mask_exp, tf.bool), x, neg_inf), axis=1)
        true_len = tf.maximum(tf.reduce_sum(mask, axis=1, keepdims=True), 1.0)
        avg_pool = tf.reduce_sum(x * mask_exp, axis=1) / true_len
        return max_pool, avg_pool


def _embedding(vocab_size, cfg: Config, embedding_matrix=None, mask_zero=True):
    if embedding_matrix is not None:
        return layers.Embedding(vocab_size, cfg.embed_dim, weights=[embedding_matrix],
                                trainable=False, mask_zero=mask_zero)
    return layers.Embedding(vocab_size, cfg.embed_dim, mask_zero=mask_zero)


def _compile(model: Model) -> Model:
    model.compile(tf.keras.optimizers.Adam(1e-3, clipnorm=1.0), loss="mse", metrics=["mae"])
    return model


def build_bigru(vocab_size: int, cfg: Config, embedding_matrix=None) -> Model:
    """Bi-GRUCF: GloVe -> Bi-GRU -> [attention, masked max pool, masked avg pool] -> dense -> rating."""
    inp = layers.Input((cfg.max_len,), dtype="int32")
    x = _embedding(vocab_size, cfg, embedding_matrix)(inp)
    x = layers.SpatialDropout1D(cfg.dropout)(x)
    x = layers.Bidirectional(layers.GRU(cfg.gru_units, return_sequences=True, dropout=0.0, use_cudnn=False))(x)
    mask = layers.Lambda(lambda t: tf.not_equal(t, 0))(inp)
    context = AdditiveAttention(cfg.gru_units)(x, mask=mask)
    max_pool, avg_pool = MaskedGlobalPooling()(x, mask=mask)
    x = layers.Concatenate()([context, max_pool, avg_pool])
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    return _compile(Model(inp, layers.Dense(1)(x), name="Bi-GRUCF"))


def build_lstm(vocab_size: int, cfg: Config, embedding_matrix=None) -> Model:
    inp = layers.Input((cfg.max_len,), dtype="int32")
    x = _embedding(vocab_size, cfg, embedding_matrix)(inp)
    x = layers.SpatialDropout1D(cfg.dropout)(x)
    x = layers.LSTM(cfg.gru_units, use_cudnn=False)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    return _compile(Model(inp, layers.Dense(1)(x), name="RNN_LSTM"))


def build_cnn(vocab_size: int, cfg: Config, embedding_matrix=None) -> Model:
    inp = layers.Input((cfg.max_len,), dtype="int32")
    x = _embedding(vocab_size, cfg, embedding_matrix, mask_zero=False)(inp)  # Conv1D does not use masks
    x = layers.SpatialDropout1D(cfg.dropout)(x)
    pools = [layers.GlobalMaxPooling1D()(layers.Conv1D(64, k, activation="relu")(x)) for k in (3, 4, 5)]
    x = layers.Concatenate()(pools)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    return _compile(Model(inp, layers.Dense(1)(x), name="CNN"))


def build_w2v_head(dim: int) -> Model:
    inp = layers.Input((dim,))
    x = layers.Dense(64, activation="relu")(inp)
    x = layers.Dropout(0.3)(x)
    return _compile(Model(inp, layers.Dense(1)(x), name="Word2Vec"))
