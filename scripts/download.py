"""Download one pinned English Wikipedia shard. Requests respects HTTPS_PROXY."""

from pathlib import Path

import requests

REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
URL = f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/{REVISION}/20231101.en/train-00000-of-00041.parquet?download=true"

if __name__ == "__main__":
    folder = Path("data")
    folder.mkdir(exist_ok=True)
    path = folder / "shard.parquet"
    if not path.exists():
        with requests.get(URL, stream=True, timeout=(20, 90)) as response:
            response.raise_for_status()
            with path.with_suffix(".part").open("wb") as f:
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
        path.with_suffix(".part").replace(path)
    (folder / "wiki-revision.txt").write_text(REVISION)
