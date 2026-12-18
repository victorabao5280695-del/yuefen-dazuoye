"""Fetch the pinned shards, resuming partial files; suitable for the cloud data disk."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests

from scripts.download import REVISION


def fetch(entry, folder, host):
    name = Path(entry["path"]).name
    number = int(name.split("-")[1])
    final = folder / f"{number:02}.parquet"
    part = final.with_suffix(".part")
    size = entry["size"]
    if final.exists() and final.stat().st_size == size:
        return
    url = f"{host}/datasets/wikimedia/wikipedia/resolve/{REVISION}/{entry['path']}"
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        try:
            while offset < size:
                end = min(size - 1, offset + 16 * 1024 * 1024 - 1)
                with requests.get(
                    url,
                    params={"download": "true", "offset": offset},
                    headers={"Range": f"bytes={offset}-{end}"},
                    stream=True,
                    timeout=(20, 150),
                ) as r:
                    r.raise_for_status()
                    if r.status_code == 206 and not r.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {offset}-"):
                        raise ValueError("Unexpected Content-Range")
                    with part.open("ab" if r.status_code == 206 else "wb") as f:
                        for chunk in r.iter_content(1024 * 1024):
                            f.write(chunk)
                offset = part.stat().st_size
            if part.stat().st_size != size:
                raise OSError(f"Incomplete transfer of shard {number}")
            pq.ParquetFile(part)
            part.replace(final)
            print("downloaded", number, flush=True)
            return
        except (requests.RequestException, OSError) as error:
            if attempt == 3:
                raise
            print("resuming shard", number, type(error).__name__, flush=True)
            time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="https://huggingface.co")
    parser.add_argument("--folder", type=Path, default=Path("data/full"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--ids", nargs="+", type=int, default=list(range(41)))
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    response = requests.get(
        f"{args.host}/api/datasets/wikimedia/wikipedia/tree/{REVISION}/20231101.en",
        params={"limit": 100},
        timeout=30,
    )
    response.raise_for_status()
    entries = [
        e
        for e in response.json()
        if int(Path(e["path"]).name.split("-")[1]) in args.ids
    ]
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda e: fetch(e, args.folder, args.host), entries))
