import argparse
import json
from pathlib import Path

import numpy as np

from src.stats import wiki

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/light.json")
    parser.add_argument("--shard", default="data/shard.parquet")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    matrix, words, info = wiki(args.shard, config)
    np.save("data/wiki.npy", matrix)
    Path("data/words.json").write_text(json.dumps(words))
    info.update(
        config=config,
        shard=str(args.shard),
        dataset_revision=Path("data/wiki-revision.txt").read_text().strip(),
    )
    Path("results/wiki.json").write_text(json.dumps(info, indent=2))
    print(info)
