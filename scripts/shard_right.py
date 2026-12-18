"""Exact target subblocks with global marginals; scan a whole Wikipedia shard."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from scripts.figure4 import experiment, save_rows
from src.stats import MONTHS, NUMBERS, SEASONS, articles, mstar

if __name__ == "__main__":
    path = Path("data/shard.parquet")
    config = json.loads(Path("configs/shard.json").read_text())
    limit = pq.ParquetFile(path).metadata.num_rows
    counts = Counter()
    docs = 0
    for doc in articles(path, limit):
        counts.update(doc)
        docs += 1
    words = sorted(counts, key=lambda w: (-counts[w], w))[: config["vocabulary_size"]]
    subset = MONTHS + SEASONS + NUMBERS
    assert set(subset) <= set(words)
    index = {w: i for i, w in enumerate(subset)}
    # Map background tokens to a single sentinel only AFTER vocabulary filtering.
    table = {w: index.get(w, len(subset)) for w in words}
    window = config["context_window"]
    forward = np.zeros((len(subset), len(subset) + 1), dtype=np.int64)
    anchors_total = tokens = 0
    for doc in articles(path, limit):
        ids = np.array([table[w] for w in doc if w in table], dtype=np.int32)
        tokens += len(ids)
        n = max(0, len(ids) - window - 1)
        anchors_total += n
        anchors = np.flatnonzero(ids[:n] < len(subset))
        left = ids[anchors]
        for distance in range(1, window + 1):
            np.add.at(forward, (left, ids[anchors + distance]), window + 1 - distance)
    block = forward[:, :-1]
    joint = (block + block.T) / (anchors_total * window * (window + 1))
    unigram = np.array([counts[w] for w in subset]) / tokens
    matrix = mstar(joint, unigram)
    rows = []
    for seed in ["fixed", *config["seeds"]]:
        controls = (
            SEASONS
            if seed == "fixed"
            else list(np.random.default_rng(seed).choice(NUMBERS, 10, replace=False))
        )
        selected = MONTHS + controls
        idx = [index[w] for w in selected]
        rows.extend(
            experiment(
                matrix[np.ix_(idx, idx)],
                selected,
                [8, 16, 22],
                "seasonal" if seed == "fixed" else "random-number",
                "wiki-shard",
                seed,
                True,
            )
        )
    save_rows("wiki-shard", rows)
    Path("results/shard.json").write_text(
        json.dumps(
            dict(
                config=config,
                articles_scanned=limit,
                articles_kept=docs,
                tokens_kept=tokens,
                raw_tokens=sum(counts.values()),
                ordered_pairs=2 * anchors_total * window,
                revision=Path("data/wiki-revision.txt").read_text().strip(),
                probe_counts={w: counts[w] for w in subset},
            ),
            indent=2,
        )
    )

