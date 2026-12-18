"""Linux cloud run, 41 pinned shards, exact windows and exact integer counts."""

import argparse
import ctypes
import json
import pickle
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.stats import MONTHS, NUMBERS, SEASONS, articles

DIR = Path("data/full")
SIZE = 25000
L = 16


def encode(path):
    meta = path.with_suffix(".pkl")
    if meta.exists():
        return
    counter = Counter()
    lookup = {}
    docs = 0
    with path.with_suffix(".bin").open("wb") as out:
        for doc in articles(path, pq.ParquetFile(path).metadata.num_rows):
            counter.update(doc)
            ids = [lookup.setdefault(w, len(lookup) + 1) for w in doc]
            ids.append(0)
            out.write(np.asarray(ids, dtype=np.uint32).tobytes())
            docs += 1
    tmp = path.with_suffix(".pkl.part")
    with tmp.open("wb") as out:
        pickle.dump((list(lookup), counter, docs), out)
    tmp.replace(meta)
    print("encoded", path.stem, docs, flush=True)


def read_meta(path):
    with path.with_suffix(".pkl").open("rb") as f:
        return pickle.load(f)


def calculate(files, workers):
    counter = Counter()
    docs = 0
    for path in files:
        _, freq, n = read_meta(path)
        counter.update(freq)
        docs += n
    ranked = sorted(counter, key=lambda w: (-counter[w], w))
    words = ranked[:SIZE]
    freq = np.array([counter[w] for w in words], dtype="float64")
    ids = {w: i for i, w in enumerate(words)}
    libpath = DIR / "count.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "src/count_full.cpp",
            "-o",
            str(libpath),
        ],
        check=True,
    )
    count = ctypes.CDLL(str(libpath.resolve())).count_documents
    pointer = np.ctypeslib.ndpointer
    count.argtypes = [
        pointer(np.uint32),
        ctypes.c_size_t,
        pointer(np.int32),
        ctypes.c_int,
        ctypes.c_int,
        pointer(np.uint64),
    ]
    count.restype = ctypes.c_uint64

    def group(paths):
        counts = np.zeros((SIZE, SIZE), dtype=np.uint64)
        anchors = 0
        for path in paths:
            local, _, _ = read_meta(path)
            lookup = np.array([-1] + [ids.get(w, -1) for w in local], dtype=np.int32)
            corpus = np.memmap(path.with_suffix(".bin"), dtype=np.uint32, mode="r")
            anchors += count(corpus, corpus.size, lookup, SIZE, L, counts)
            print("counted", path.stem, flush=True)
        return counts, anchors

    total = np.zeros((SIZE, SIZE), dtype=np.uint64)
    anchors = 0
    with ThreadPoolExecutor(workers) as pool:
        for counts, n in pool.map(group, [files[i::workers] for i in range(workers)]):
            total += counts
            anchors += n
    del counts
    unigram = freq / freq.sum()
    target = np.lib.format.open_memmap(
        DIR / "mstar.part.npy", mode="w+", dtype=np.float32, shape=(SIZE, SIZE)
    )
    for start in range(0, SIZE, 128):
        sl = slice(start, start + 128)
        joint = (total[sl] + total[:, sl].T) / (anchors * L * (L + 1))
        expected = unigram[sl, None] * unigram[None, :]
        target[sl] = 2 * (joint - expected) / (joint + expected)
    del target
    (DIR / "words.json").write_text(json.dumps(words))
    Path("results/full.json").write_text(
        json.dumps(
            dict(
                shards=len(files),
                articles_scanned=sum(pq.ParquetFile(p).metadata.num_rows for p in files),
                top65535_tokens=sum(counter[w] for w in ranked[:65535]),
                unique_words=len(counter),
                articles_kept=docs,
                raw_tokens=sum(counter.values()),
                tokens_kept=int(freq.sum()),
                ordered_pairs=2 * anchors * L,
                revision=Path("data/wiki-revision.txt").read_text().strip(),
                vocab=SIZE,
                window=L,
                count_dtype="uint64",
                matrix_dtype="float32",
            ),
            indent=2,
        )
    )
    (DIR / "mstar.part.npy").replace(DIR / "mstar.npy")


def analyze():
    import torch

    from scripts.figure4 import experiment, save_rows
    from src.geometry import gram_corr, measure, project
    from src.plots import panel

    target = np.load(DIR / "mstar.npy", mmap_mode="r")
    words = json.loads((DIR / "words.json").read_text())
    ids = [words.index(w) for w in MONTHS]
    rows = []
    originals = {}
    for ablated in (False, True):
        tensor = torch.tensor(target, device="cuda")
        if ablated:
            tensor[np.ix_(ids, ids)] = 0
        vals, vec = torch.linalg.eigh(tensor)
        order = torch.argsort(vals.abs(), descending=True)[:1000]
        values = vals[order].cpu().double().numpy()
        months = vec[ids][:, order].cpu().double().numpy() * np.sqrt(abs(values))
        del tensor, vals, vec
        projections = {d: project(months[:, :d], True) for d in (64, 128, 256, 1000)}
        for d, (xy, gram) in projections.items():
            if not ablated:
                originals[d] = gram
            rows.append(
                dict(
                    source="wiki-full",
                    scope="vocab",
                    seed="fixed",
                    ablated=int(ablated),
                    dim=d,
                    **measure(xy, gram),
                    corr_intact=gram_corr(gram, originals[d]),
                    corr_largest_dim=gram_corr(gram, projections[1000][1]),
                    context_words="",
                )
            )
        shown = [words.index(w) for w in MONTHS + SEASONS]
        block = target[np.ix_(shown, shown)].copy()
        if ablated:
            block[:12, :12] = 0
        stem = "wiki-full_vocab_fixed_" + ("ablated" if ablated else "intact")
        panel(
            Path("results/figures") / (stem + ".png"),
            stem,
            block,
            MONTHS + SEASONS,
            xy,
            gram,
            values,
        )
        np.savez(
            Path("results") / (stem + ".npz"),
            block=block,
            labels=MONTHS + SEASONS,
            xy=xy,
            gram=gram,
            eigenvalues=values,
        )
    for seed in ["fixed", 42, 43, 44]:
        controls = (
            SEASONS
            if seed == "fixed"
            else list(np.random.default_rng(seed).choice(NUMBERS, 10, replace=False))
        )
        sub = MONTHS + controls
        idx = [words.index(w) for w in sub]
        rows.extend(
            experiment(
                target[np.ix_(idx, idx)].astype("float64"),
                sub,
                [8, 16, 22],
                "seasonal" if seed == "fixed" else "random-number",
                "wiki-full",
                seed,
                True,
            )
        )
    save_rows("wiki-full", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["encode", "count", "analyze"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    files = sorted(DIR.glob("*.parquet"))
    if args.stage == "encode":
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(encode, files))
    elif args.stage == "count":
        if {p.stem for p in files} != {f"{i:02}" for i in range(41)}:
            raise ValueError("Full experiment requires all 41 shards")
        calculate(files, args.workers)
    else:
        analyze()

