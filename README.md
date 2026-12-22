# Bi-GRUCF: Review-Based Collaborative Filtering with Bi-GRU and Attention

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Preprint-10.20944%2Fpreprints202410.1949.v1-blue)](https://doi.org/10.20944/preprints202410.1949.v1)

Code for the paper:

> Ghabayen, A. S., Elaklouk, A. M. S., Zunaidi, M. R., Mat Diah, N., Khan, A. A., & Prabuwono, A. S. (2024).
> **Enhancing Collaborative Filtering with Deep Neural Networks and User Reviews.** *Preprints.org.*
> doi:[10.20944/preprints202410.1949.v1](https://doi.org/10.20944/preprints202410.1949.v1)

## Overview

**Bi-GRUCF** predicts ratings from the text of user reviews. A bidirectional GRU encodes each review; an additive attention layer and mask-aware max/average pooling summarise it; a small dense head predicts the rating. Using review text helps where the rating matrix alone is sparse.

```
review text ─► GloVe 300d ─► Bi-GRU ─┬─► additive attention ─────┐
                                      └─► masked max + avg pooling ┴─► dense ─► rating
```

## Experimental protocol

| | |
|---|---|
| **Models** | Bi-GRUCF; rating-only baselines **SVD** and **NMFRS** (matrix factorization); review-text baselines **Word2Vec**, **LSTM** and **CNN** |
| **Data** | Amazon Reviews 5-core: Electronics, Movies & TV, CDs & Vinyl ([Stanford SNAP](https://snap.stanford.edu/data/amazon/productGraph/)), downloaded automatically |
| **Split** | Leakage-safe 80 / 10 / 10; early stopping on validation; test set used once |
| **Fairness** | Same split, seed and hyperparameters for every model; vocabulary and Word2Vec fitted on training reviews only |
| **Repetition** | 5 independent runs (seeds 100–104); mean ± std reported |
| **Rating metrics** | MAE, RMSE |
| **Ranking metrics** | Precision@K, Recall@K, F1@K (K = 5, 10, 20), leave-one-out with 99 sampled negatives per user ([He et al., 2017](https://doi.org/10.1145/3038912.3052569)) |
| **Significance** | Paired t-test of each baseline against Bi-GRUCF across runs |

## Repository structure

```
bi-grucf-review-recommender/
├── src/bigrucf/
│   ├── config.py        # hyperparameters and dataset URLs
│   ├── data.py          # loading, tokenization, vocabulary, leakage-safe split, GloVe
│   ├── models.py        # Bi-GRUCF, LSTM, CNN, attention and masked pooling layers
│   ├── baselines.py     # SVD / NMFRS matrix factorization, Word2Vec features
│   ├── evaluation.py    # MAE/RMSE, negative-sampling ranking metrics, paired t-tests
│   └── experiment.py    # training loop, resumable results, summaries
├── scripts/
│   └── run_experiments.py   # command-line entry point
├── notebooks/
│   └── bi_grucf_full_comparison.ipynb   # the same experiment as one Kaggle/Colab notebook
├── tests/               # unit tests (pytest)
├── pyproject.toml
└── requirements.txt
```

## Quick start

```bash
git clone https://github.com/Ayman-Ghabayen/bi-grucf-review-recommender.git
cd bi-grucf-review-recommender
pip install -e ".[dev]"

# quick check: one dataset, 5,000 reviews, 2 runs
python scripts/run_experiments.py --datasets Electronics --max-records 5000 --runs 2

# full protocol: all datasets, full 5-core files, 5 runs (GPU recommended)
python scripts/run_experiments.py --max-records 0
```

Datasets and GloVe (~822 MB) are downloaded to `data/` on first use. Results go to `results/`:

| File | Content |
|---|---|
| `all_per_run_results.csv` | every (dataset, run, model), written as soon as it finishes; reruns skip completed rows |
| `summary_mean_std.csv` | mean ± std of every metric per dataset and model |
| `paired_tests.csv` | paired t-tests against Bi-GRUCF |

On Kaggle or Colab, open [`notebooks/bi_grucf_full_comparison.ipynb`](notebooks/bi_grucf_full_comparison.ipynb), turn on GPU and Internet, and run all cells.

## Tests

```bash
pytest -q
```

The tests cover tokenization, the vocabulary, the split, ranking metrics (including random tie-breaking), mask-aware pooling and the model shapes.

## Citation

```bibtex
@article{ghabayen2024bigrucf,
  title   = {Enhancing Collaborative Filtering with Deep Neural Networks and User Reviews},
  author  = {Ghabayen, Ayman S. and Elaklouk, Ahmed M. S. and Zunaidi, M. R. and Mat Diah, N. and Khan, A. A. and Prabuwono, A. S.},
  journal = {Preprints.org},
  year    = {2024},
  doi     = {10.20944/preprints202410.1949.v1}
}
```

## Author

**Ayman Ghabayen, Ph.D.** — [Google Scholar](https://scholar.google.com/citations?user=DE4HIMEAAAAJ) · [LinkedIn](https://www.linkedin.com/in/ayman-ghabayen/) · [ORCID](https://orcid.org/0000-0002-2271-9994)
