"""Fetch only the two pinned WikiText shards used by the CPU pilot."""
from pathlib import Path
import hashlib
import requests

ROOT = "https://huggingface.co/datasets/Salesforce/wikitext"
REV = "b08601e04326c79dfdd32d625aee71d232d685c3"

def main():
    dest = Path("runs/pretrain-data")
    dest.mkdir(parents=True, exist_ok=True)
    listing = requests.get(
        "https://huggingface.co/api/datasets/Salesforce/wikitext/tree/" + REV + "/wikitext-103-raw-v1",
        timeout=30)
    listing.raise_for_status()
    for split, parts in [("validation", "00001"), ("train", "00002")]:
        name = f"wikitext-103-raw-v1/{split}-00000-of-{parts}.parquet"
        entry = next(e for e in listing.json() if e["path"] == name)
        final = dest / (split + ".parquet")
        temp = dest / (split + ".tmp")
        if not final.exists():
            with requests.get(f"{ROOT}/resolve/{REV}/{name}", stream=True, timeout=(20,90)) as response:
                response.raise_for_status()
                with temp.open("wb") as f:
                    for block in response.iter_content(1<<20):
                        f.write(block)
        path = final if final.exists() else temp
        with path.open('rb') as f:
            digest = hashlib.file_digest(f,'sha256').hexdigest()
        if digest != entry["lfs"]["oid"]:
            raise ValueError(f"Unverified {split} shard")
        if path != final:
            path.replace(final)
        print(f"Verified {split}: {final.stat().st_size:,} bytes",flush=True)

if __name__ == "__main__":
    main()
