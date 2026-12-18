import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.geometry import factor, gram_corr, measure, project
from src.plots import panel
from src.stats import MONTHS, NUMBERS, SEASONS, synthetic

OUT = Path("results")
FIG = OUT / "figures"


def experiment(matrix, words, dims, scope, source, seed, draw):
    ids = [words.index(w) for w in MONTHS]
    shown = (
        [words.index(w) for w in MONTHS + SEASONS]
        if scope == "vocab"
        else list(range(len(words)))
    )
    labels = [words[i] for i in shown]
    records = []
    originals = {}
    for ablated in (False, True):
        target = matrix.copy() if ablated else matrix
        if ablated:
            target[np.ix_(ids, ids)] = 0
        embedding, values = factor(target, max(dims))
        projections = {d: project(embedding[ids, :d], scope == "vocab") for d in dims}
        for d, (xy, gram) in projections.items():
            if not ablated:
                originals[d] = gram
            rec = dict(
                source=source,
                scope=scope,
                seed=seed,
                ablated=int(ablated),
                dim=d,
                **measure(xy, gram),
                corr_intact=gram_corr(gram, originals[d]),
                corr_largest_dim=gram_corr(gram, projections[max(dims)][1]),
                context_words=" ".join(words[12:]) if scope != "vocab" else "",
            )
            records.append(rec)
            if draw and d == max(dims):
                name = f"{source}_{scope}_{seed}_" + (
                    "ablated" if ablated else "intact"
                )
                block = target[np.ix_(shown, shown)]
                panel(
                    FIG / (name + ".png"),
                    name.replace("_", " "),
                    block,
                    labels,
                    xy,
                    gram,
                    values,
                )
                np.savez(
                    OUT / (name + ".npz"),
                    block=block,
                    labels=labels,
                    xy=xy,
                    gram=gram,
                    eigenvalues=values,
                )
    return records


def run(config, dataset):
    rows = []
    seeds = config["seeds"]
    if dataset == "synthetic":
        for seed in seeds:
            for seasonal in [True, False]:
                matrix, words = synthetic(config, seed, seasonal)
                source = "synthetic-seasonal" if seasonal else "synthetic-independent"
                rows.extend(
                    experiment(
                        matrix,
                        words,
                        [16, 32, 64],
                        "vocab",
                        source,
                        seed,
                        seed == seeds[0],
                    )
                )
    else:
        info = json.loads((OUT / "wiki.json").read_text())
        for key in ["articles", "vocabulary_size", "context_window"]:
            if info["config"][key] != config[key]:
                raise ValueError(
                    "Re-run scripts.prepare for the requested corpus settings"
                )
        matrix = np.load("data/wiki.npy")
        words = json.loads(Path("data/words.json").read_text())
        rows.extend(
            experiment(
                matrix, words, config["embedding_dims"], "vocab", "wiki", "fixed", True
            )
        )
        for seed in ["fixed", *seeds]:
            controls = (
                SEASONS
                if seed == "fixed"
                else list(
                    np.random.default_rng(seed).choice(NUMBERS, 10, replace=False)
                )
            )
            subset = MONTHS + controls
            idx = [words.index(w) for w in subset]
            scope = "seasonal" if seed == "fixed" else "random-number"
            rows.extend(
                experiment(
                    matrix[np.ix_(idx, idx)],
                    subset,
                    [8, 16, 22],
                    scope,
                    "wiki",
                    seed,
                    True,
                )
            )
    save_rows(dataset, rows)


def save_rows(dataset, rows):
    path = OUT / "metrics.csv"
    if path.exists():
        with path.open(newline="") as f:
            old = [
                r
                for r in csv.DictReader(f)
                if r["source"] != dataset
                and not (
                    dataset == "synthetic" and r["source"].startswith("synthetic-")
                )
            ]
        rows = old + rows
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["synthetic", "wiki"])
    parser.add_argument("--config", default="configs/light.json")
    args = parser.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    run(json.loads(Path(args.config).read_text()), args.dataset)
