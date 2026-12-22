import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from bigrucf.config import Config  # noqa: E402
from bigrucf.models import MaskedGlobalPooling, build_bigru, build_cnn, build_lstm  # noqa: E402

CFG = Config(max_len=12, embed_dim=8, gru_units=4)


@pytest.mark.parametrize("builder", [build_bigru, build_lstm, build_cnn])
def test_models_predict_one_rating_per_review(builder):
    model = builder(vocab_size=30, cfg=CFG)
    X = np.random.default_rng(0).integers(1, 30, size=(5, CFG.max_len)).astype("int32")
    X[:, 8:] = 0  # padding
    assert model.predict(X, verbose=0).shape == (5, 1)


def test_bigru_uses_pretrained_embeddings_frozen():
    matrix = np.random.default_rng(0).normal(size=(30, CFG.embed_dim)).astype("float32")
    model = build_bigru(30, CFG, embedding_matrix=matrix)
    emb = next(layer for layer in model.layers if layer.__class__.__name__ == "Embedding")
    assert not emb.trainable
    np.testing.assert_allclose(emb.get_weights()[0], matrix)


def test_masked_pooling_ignores_padding():
    x = tf.constant([[[1.0], [3.0], [-100.0]]])
    mask = tf.constant([[True, True, False]])
    max_pool, avg_pool = MaskedGlobalPooling()(x, mask=mask)
    assert float(max_pool[0, 0]) == 3.0
    assert float(avg_pool[0, 0]) == 2.0
