"""Run after access to google/gemma-2-2b has been granted."""

import csv
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from src.geometry import gram_corr, measure, project
from src.plots import heat, plt
from src.stats import MONTHS


def main():
    import torch
    from huggingface_hub import model_info
    from transformer_lens import HookedTransformer

    repo = "google/gemma-2-2b"
    revision = model_info(repo).sha
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HookedTransformer.from_pretrained(
        "gemma-2-2b", device=device, revision=revision
    )
    model.eval()
    prompts = [f"The month of the year is {w.title()}" for w in MONTHS]
    names = [f"blocks.{i}.hook_resid_post" for i in range(model.cfg.n_layers)]
    ids, vectors = [], []
    with torch.inference_mode():
        for prompt in prompts:
            tokens = model.to_tokens(prompt)
            ids.append(tokens[0].cpu().tolist())
            _, cache = model.run_with_cache(
                tokens, names_filter=names, return_type=None
            )
            vectors.append(
                np.stack([cache[n][0, -1].float().cpu().numpy() for n in names])
            )
    activations = np.stack(vectors, axis=1)
    out = Path("results")
    np.save(out / "gemma_resid_post.npy", activations)
    (out / "gemma.json").write_text(
        json.dumps(
            dict(
                repo=repo,
                revision=revision,
                prompts=prompts,
                ids=ids,
                token_strings=[model.tokenizer.convert_ids_to_tokens(i) for i in ids],
                hooks=names,
                position=-1,
                device=device,
                transformer_lens=importlib.metadata.version("transformer-lens"),
                dtype=str(next(model.parameters()).dtype),
            ),
            indent=2,
        )
    )
    rows = []
    prev = None
    for i, layer in enumerate(activations):
        xy, gram = project(layer / 20)  # Fig. 1 display scale
        row = dict(
            block=i,
            **measure(xy, gram),
            corr_previous=gram_corr(prev, gram) if i else None,
        )
        rows.append(row)
        prev = gram
        if i % 6 == 0:
            fig, axes = plt.subplots(
                2,
                min(6, len(names) - i),
                squeeze=False,
                figsize=(3 * min(6, len(names) - i), 6),
                layout="constrained",
            )
        ax = axes[0, i % 6]
        ax.scatter(*xy.T, s=10)
        for (x, y), w in zip(xy, MONTHS):
            ax.annotate(w[:3], (x, y), fontsize=7)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"Block {i}")
        heat(axes[1, i % 6], gram, [w[:3] for w in MONTHS], "Centered Gram")
        if i % 6 == 5 or i == len(names) - 1:
            fig.savefig(out / "figures" / f"gemma_blocks_to_{i}.png", dpi=150)
            plt.close(fig)
    with (out / "gemma_layers.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
