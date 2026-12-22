import gzip
import json

import numpy as np

from bigrucf.data import IdMap, Vocabulary, load_amazon_reviews, split_records, tokenize


def test_tokenize_lowercases_and_handles_empty():
    assert tokenize("Great PRODUCT, works!") == ["great", "product", "works"]
    assert tokenize("") == []
    assert tokenize(None) == []
    assert tokenize("!!! ???") == []


def test_vocabulary_reserves_pad_and_unk():
    vocab = Vocabulary(max_size=10).fit([["good", "good", "bad"], ["good"]])
    assert vocab.word2id["<PAD>"] == 0 and vocab.word2id["<UNK>"] == 1
    assert vocab.word2id["good"] == 2
    enc = vocab.encode(["good", "unseen"], max_len=4)
    assert enc.tolist() == [2, Vocabulary.UNK, 0, 0]
    assert vocab.encode([], max_len=3).tolist() == [Vocabulary.UNK, 0, 0]


def test_split_is_disjoint_complete_and_reproducible():
    records = [{"id": i} for i in range(100)]
    train, val, test = split_records(records, seed=1)
    assert (len(train), len(val), len(test)) == (80, 10, 10)
    ids = [r["id"] for r in train + val + test]
    assert sorted(ids) == list(range(100))
    assert split_records(records, seed=1)[2] == test


def test_idmap_marks_unknown_ids():
    train = [{"user": "a", "item": "x", "rating": 5.0}]
    users, items, ratings = IdMap().fit(train).encode([{"user": "b", "item": "x", "rating": 3.0}])
    assert users.tolist() == [-1] and items.tolist() == [0]
    assert ratings.dtype == np.float32


def test_load_amazon_reviews_skips_bad_lines(tmp_path):
    path = tmp_path / "r.json.gz"
    lines = [
        {"reviewerID": "u1", "asin": "i1", "overall": 5.0, "reviewText": "nice"},
        {"asin": "i2", "overall": 4.0},
        {"reviewerID": "u2", "asin": "i3", "overall": 2.0},
    ]
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
        f.write("not json\n")
    records = load_amazon_reviews(str(path))
    assert [r["user"] for r in records] == ["u1", "u2"]
    assert records[1]["review"] == ""
