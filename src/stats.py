import calendar
import re
from collections import Counter

import numpy as np

MONTHS = [name.lower() for name in calendar.month_name[1:]]
SEASONS = "winter ski easter flower spring summer hurricane autumn halloween christmas".split()
NUMBERS = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen".split()


def tokenize(text):
    text = re.sub(r"\d+,\d+", "", text.lower())
    text = re.sub(r"\d+\.\d+", "", text)
    text = re.sub(r"(?<=[a-z])'(?=[a-z])", "", text)
    return re.sub("[^a-z0-9]+", " ", text).split()


def articles(path, limit):
    import pyarrow.parquet as pq

    seen = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["text"]):
        for record in batch.column(0):
            if seen >= limit:
                return
            seen += 1
            words = tokenize(record.as_py())
            if len(words) >= 200:
                yield words


def count_window(forward, ids, window):
    anchors = max(0, len(ids) - window - 1)  # exact upstream range
    for distance in range(1, window + 1):
        np.add.at(
            forward,
            (ids[:anchors], ids[distance : distance + anchors]),
            window + 1 - distance,
        )
    return 2 * window * anchors


def wiki(path, config):
    counts = Counter()
    for doc in articles(path, config["articles"]):
        counts.update(doc)
    ranked = sorted(counts, key=lambda w: (-counts[w], w))
    required = MONTHS + SEASONS + NUMBERS
    if set(required) - counts.keys():
        raise ValueError(f"Missing probe words: {set(required) - counts.keys()}")
    size = config["vocabulary_size"]
    top = ranked[:size]
    # Reserve probe slots before counting. Preserve frequency order for all other slots.
    keep = set(required)
    words = required + [w for w in ranked if w not in keep][: size - len(required)]
    index = {w: i for i, w in enumerate(words)}
    forward = np.zeros((len(words), len(words)), dtype=np.int64)
    window = config["context_window"]
    pairs = docs = tokens = 0
    for doc in articles(path, config["articles"]):
        ids = np.array([index[w] for w in doc if w in index], dtype=np.int32)
        docs += 1
        tokens += len(ids)
        pairs += count_window(forward, ids, window)
    joint = (forward + forward.T).astype("float64")
    joint /= pairs * (window + 1) / 2
    freq = np.array([counts[w] for w in words])
    return (
        mstar(joint, freq / freq.sum()),
        words,
        dict(
            articles_kept=docs,
            tokens_kept=tokens,
            raw_tokens=sum(counts.values()),
            ordered_pairs=pairs,
            reserved_outside_top=[w for w in required if w not in top],
            probe_counts={w: counts[w] for w in required},
            joint_mass=float(joint.sum()),
        ),
    )


def mstar(joint, unigram):
    expected = np.outer(unigram, unigram)
    return 2 * (joint - expected) / (joint + expected)


def synthetic(config, seed, seasonal):
    rng = np.random.default_rng(seed)
    words = MONTHS + SEASONS + NUMBERS + [f"noise{i}" for i in range(45)]
    t = np.arange(12)[:, None] * 2 * np.pi / 12

    def distribution(phases):
        weights = np.exp(2 * np.cos(t - np.asarray(phases) * 2 * np.pi / 12))
        return weights / weights.sum(axis=1, keepdims=True)

    months = distribution(np.arange(12))
    contexts = (
        distribution([0, 1, 3, 4, 3, 6, 8, 9, 9, 11])
        if seasonal
        else np.full((12, 10), 0.1)
    )
    noise = config["noise"]
    probs = np.column_stack(
        [
            months * (1 - noise) / 2,
            contexts * (1 - noise) / 2,
            np.full((12, len(words) - 22), noise / (len(words) - 22)),
        ]
    )
    # Draw two independent words given the same latent time.
    bins = rng.multinomial(config["synthetic_pairs"], np.full(12, 1 / 12))
    pairs = np.zeros((len(words), len(words)))
    for p, n in zip(probs, bins):
        a, b = rng.choice(len(words), size=(2, n), p=p)
        np.add.at(pairs, (a, b), 1)
    joint = (pairs + pairs.T) / (2 * bins.sum())
    return mstar(joint, joint.sum(axis=1)), words
