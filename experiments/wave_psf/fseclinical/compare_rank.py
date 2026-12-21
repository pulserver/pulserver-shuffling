"""Score a CPU checkpoint in its own temporal coordinates and physical frames."""

import sys
from pathlib import Path

import numpy as np

import early_metrics as early
import rank_metrics
import rank_regions


def score(step):
    rank = np.load("results/basis.npy").shape[1]
    assert rank in (2, 3)
    raw = Path(f"r{rank}") / f"{early.LABEL}_c{step}.npy"
    if step in (8, 12):
        name = early.LABEL + ("" if step == 8 else f"_step{step}")
        rank_metrics.score(name, raw, rank=rank)
        rank_regions.run(name, raw, rank=rank)
    early.run(step=step, rank=rank)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        score(int(n))
