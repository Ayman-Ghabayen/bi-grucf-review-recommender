"""Run the full Bi-GRUCF comparison from the command line.

Examples
--------
Quick test on 5,000 reviews of one dataset:
    python scripts/run_experiments.py --datasets Electronics --max-records 5000 --runs 2

Full protocol (all datasets, 5 runs, full 5-core files):
    python scripts/run_experiments.py --max-records 0
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from bigrucf import DATASETS, MODELS, Config  # noqa: E402
from bigrucf.config import GLOVE_URL  # noqa: E402
from bigrucf.data import download, download_glove, load_amazon_reviews, load_glove  # noqa: E402
from bigrucf.evaluation import paired_tests  # noqa: E402
from bigrucf.experiment import run_experiments, summarize  # noqa: E402


def parse_args() -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--runs", type=int, default=5, help="independent runs (seeds)")
    p.add_argument("--max-records", type=int, default=5000, help="0 = full dataset")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--no-glove", action="store_true", help="random embeddings (smoke tests only)")
    a = p.parse_args()
    cfg = Config(datasets=a.datasets, models=a.models, n_runs=a.runs,
                 max_records=a.max_records or None, epochs=a.epochs,
                 data_dir=a.data_dir, output_dir=a.output_dir,
                 glove_path=os.path.join(a.data_dir, "glove.6B.300d.txt"))
    cfg.use_glove = not a.no_glove
    return cfg


def main() -> None:
    cfg = parse_args()
    glove = None
    if cfg.use_glove:
        glove = load_glove(download_glove(cfg.glove_path, GLOVE_URL), cfg.embed_dim)
    datasets = {}
    for name in cfg.datasets:
        path = download(DATASETS[name], os.path.join(cfg.data_dir, f"{name}.json.gz"))
        datasets[name] = load_amazon_reviews(path, cfg.max_records)

    per_run = run_experiments(datasets, cfg, glove)
    summary = summarize(per_run, cfg)
    summary.to_csv(os.path.join(cfg.output_dir, "summary_mean_std.csv"), index=False)
    paired_tests(per_run).to_csv(os.path.join(cfg.output_dir, "paired_tests.csv"), index=False)
    print(f"\nResults written to {cfg.output_dir}/")


if __name__ == "__main__":
    main()
