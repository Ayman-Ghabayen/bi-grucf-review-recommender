"""Experiment configuration for Bi-GRUCF and its baselines."""
from __future__ import annotations

from dataclasses import dataclass, field

AMAZON_BASE = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles"

DATASETS = {
    "Electronics": f"{AMAZON_BASE}/reviews_Electronics_5.json.gz",
    "Movies_and_TV": f"{AMAZON_BASE}/reviews_Movies_and_TV_5.json.gz",
    "CDs_and_Vinyl": f"{AMAZON_BASE}/reviews_CDs_and_Vinyl_5.json.gz",
}

GLOVE_URL = "http://nlp.stanford.edu/data/glove.6B.zip"

MODELS = ["SVD", "NMFRS", "Word2Vec", "RNN_LSTM", "CNN", "Bi-GRUCF"]
CF_MODELS = ("SVD", "NMFRS")


@dataclass
class Config:
    """All hyperparameters of the experimental protocol.

    The same values are used for every model, so the comparison is fair.
    """

    seed_base: int = 100
    n_runs: int = 5
    max_records: int | None = 5000  # None = full 5-core dataset
    epochs: int = 15
    batch_size: int = 128
    patience: int = 3
    max_len: int = 200
    vocab_size: int = 20000
    embed_dim: int = 300  # matches GloVe 6B 300d
    gru_units: int = 40
    dropout: float = 0.30
    cf_factors: int = 20
    cf_epochs: int = 30
    cf_lr: float = 0.01
    relevance_threshold: float = 4.0
    n_negatives: int = 99  # leave-one-out with negative sampling (NCF protocol)
    k_values: tuple[int, ...] = (5, 10, 20)
    models: list[str] = field(default_factory=lambda: list(MODELS))
    datasets: list[str] = field(default_factory=lambda: list(DATASETS))
    data_dir: str = "data"
    glove_path: str = "data/glove.6B.300d.txt"
    output_dir: str = "results"
