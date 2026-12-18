"""Hand-check the count, probability and normalized association of one word pair."""
from pathlib import Path

import numpy as np

from src.stats import count_window, mstar, tokenize


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "classroom" / "tiny.txt"
    words = tokenize(path.read_text(encoding="utf-8"))
    vocab = sorted(set(words))
    tokens = np.array([vocab.index(w) for w in words])
    counts = np.zeros((len(vocab), len(vocab)), dtype=int)
    count_window(counts, tokens, window=2)
    counts = counts + counts.T
    joint = counts / counts.sum()
    unigram = np.bincount(tokens) / len(tokens)
    i, j = vocab.index("january"), vocab.index("winter")
    value = mstar(joint, unigram)[i, j]
    print(f"tokens = {words}\nweighted counts ({', '.join(vocab)})\n{counts}")
    print(f"P(Jan,winter) = {joint[i,j]:.6f}; P(Jan)P(winter) = {unigram[i]*unigram[j]:.6f}; M* = {value:.6f}")
    np.testing.assert_allclose(value, 10 / 11)
