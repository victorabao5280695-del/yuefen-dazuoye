"""Check configured API operations; store no keys, URLs, headers or error bodies."""

import json
import os
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv

from src.geometry import measure, project
from src.plots import heat, plt
from src.stats import MONTHS


def call(base, key, path, payload):
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return requests.post(
        base.rstrip("/") + "/" + path,
        headers=headers,
        json=payload,
        timeout=45,
        allow_redirects=False,
    )


def main():
    load_dotenv(".env")
    report = {}
    base, key, model = (
        os.getenv("OPENAI_" + k) for k in ["BASE_URL", "API_KEY", "MODEL"]
    )
    if base and model:
        r = call(
            base,
            key,
            "chat/completions",
            dict(
                model=model,
                messages=[dict(role="user", content="Say OK.")],
                max_tokens=4,
            ),
        )
        report["chat_status"] = r.status_code
        if r.ok:
            report["chat_choices_present"] = bool(r.json().get("choices"))
    emb_base = os.getenv("EMBEDDING_BASE_URL") or base
    emb_key = (
        os.getenv("EMBEDDING_API_KEY")
        if emb_base != base
        else os.getenv("EMBEDDING_API_KEY", key)
    )
    emb_model = os.getenv("EMBEDDING_MODEL") or model
    if emb_base and emb_model:
        prompts = [f"The month of the year is {w.title()}" for w in MONTHS]
        r = call(emb_base, emb_key, "embeddings", dict(model=emb_model, input=prompts))
        report["embeddings_status"] = r.status_code
        if r.ok:
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            if [x["index"] for x in data] != list(range(12)):
                raise ValueError("Unexpected embedding indices")
            embeddings = np.asarray([x["embedding"] for x in data])
            xy, gram = project(embeddings)
            report.update(model=emb_model, prompts=prompts, **measure(xy, gram))
            np.save("results/api_embeddings.npy", embeddings)
            fig, (ax, bx) = plt.subplots(1, 2, layout="constrained", figsize=(8, 4))
            ax.scatter(*xy.T)
            ax.set_aspect("equal", adjustable="datalim")
            for p, w in zip(xy, MONTHS):
                ax.annotate(w[:3], p)
            ax.set_title("API embeddings / PC1 and PC2")
            heat(bx, gram, [w[:3] for w in MONTHS], "Centered Gram")
            fig.savefig("results/figures/api_embeddings.png", dpi=150)
            plt.close(fig)
    report["chat_configured"] = bool(base and model)
    report["embeddings_configured"] = bool(emb_base and emb_model)
    Path("results/api_capabilities.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
