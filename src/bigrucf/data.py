"""Data loading, tokenization, vocabulary and the leakage-safe split."""
from __future__ import annotations

import gzip
import json
import os
import re
import urllib.request
import zipfile
from collections import Counter

import numpy as np

TOKEN_RE = re.compile(r"[A-Za-z']+")


def download(url: str, path: str) -> str:
    """Download ``url`` to ``path`` once; later calls reuse the file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not os.path.exists(path):
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, path)
    return path


def download_glove(glove_path: str, url: str) -> str:
    """Download GloVe 6B (~822 MB) and extract the 300d vectors."""
    if os.path.exists(glove_path):
        return glove_path
    folder = os.path.dirname(glove_path) or "."
    zip_path = download(url, os.path.join(folder, "glove.6B.zip"))
    with zipfile.ZipFile(zip_path) as zf:
        zf.extract(os.path.basename(glove_path), folder)
    return glove_path


def load_amazon_reviews(path: str, max_records: int | None = None) -> list[dict]:
    """Read an Amazon 5-core ``.json.gz`` file into a list of records."""
    records = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not all(k in r for k in ("reviewerID", "asin", "overall")):
                continue
            records.append({
                "user": str(r["reviewerID"]),
                "item": str(r["asin"]),
                "rating": float(r["overall"]),
                "review": (r.get("reviewText") or "").strip(),
                "time": int(r.get("unixReviewTime", 0) or 0),
            })
            if max_records is not None and len(records) >= max_records:
                break
    return records


def tokenize(text: str | None) -> list[str]:
    """Lower-case word tokens. Empty or symbol-only reviews return ``[]``;
    ``Vocabulary.encode`` maps those to the reserved UNK index."""
    return TOKEN_RE.findall((text or "").lower())


def split_records(records, seed, train_frac=0.8, val_frac=0.1):
    """Random 80/10/10 split. The test part is used only once, at the end."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(records))
    rng.shuffle(idx)
    n = len(idx)
    ntr, nv = int(n * train_frac), int(n * val_frac)
    return ([records[i] for i in idx[:ntr]],
            [records[i] for i in idx[ntr:ntr + nv]],
            [records[i] for i in idx[ntr + nv:]])


class Vocabulary:
    """Word-to-index map fitted on training reviews only."""

    PAD = 0
    UNK = 1

    def __init__(self, max_size: int = 20000):
        self.max_size = max_size
        self.word2id = {"<PAD>": self.PAD, "<UNK>": self.UNK}

    def fit(self, token_lists):
        counts = Counter()
        for tokens in token_lists:
            counts.update(tokens)
        for i, (word, _) in enumerate(counts.most_common(self.max_size - 2), start=2):
            self.word2id[word] = i
        return self

    def encode(self, tokens, max_len):
        ids = [self.word2id.get(t, self.UNK) for t in tokens[:max_len]]
        if not ids:
            ids = [self.UNK]
        return np.asarray(ids + [self.PAD] * max(0, max_len - len(ids)), dtype=np.int32)

    def __len__(self):
        return len(self.word2id)


class IdMap:
    """User and item ids for the rating-only baselines (unknown ids = -1)."""

    def __init__(self):
        self.user2id, self.item2id = {}, {}

    def fit(self, records):
        self.user2id = {u: i for i, u in enumerate(sorted({r["user"] for r in records}))}
        self.item2id = {it: i for i, it in enumerate(sorted({r["item"] for r in records}))}
        return self

    def encode(self, records):
        users = np.array([self.user2id.get(r["user"], -1) for r in records], dtype=np.int32)
        items = np.array([self.item2id.get(r["item"], -1) for r in records], dtype=np.int32)
        ratings = np.array([r["rating"] for r in records], dtype=np.float32)
        return users, items, ratings


def vectorize_text(records, vocab, max_len):
    X = np.stack([vocab.encode(tokenize(r["review"]), max_len) for r in records])
    y = np.asarray([r["rating"] for r in records], dtype=np.float32)
    return X, y


def load_glove(path: str, embed_dim: int = 300) -> dict:
    """Read the GloVe file once into ``{word: vector}``."""
    vectors = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            vec = np.asarray(parts[1:], dtype="float32")
            if vec.shape[0] == embed_dim:
                vectors[parts[0]] = vec
    return vectors


def build_embedding_matrix(glove: dict, vocab: Vocabulary, embed_dim: int = 300):
    """Embedding matrix for ``vocab``; words missing from GloVe stay random."""
    mat = np.random.normal(scale=0.1, size=(len(vocab), embed_dim)).astype("float32")
    mat[Vocabulary.PAD] = 0.0
    for word, idx in vocab.word2id.items():
        if word in glove:
            mat[idx] = glove[word]
    return mat
