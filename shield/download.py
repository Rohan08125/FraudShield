"""Fetch the documented public benchmark, verifying before replacement."""
import hashlib
import shutil
import urllib.request
from pathlib import Path

from .train import SHA

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"


def main():
    path = Path("data/creditcard.csv")
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with urllib.request.urlopen(URL, timeout=90) as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    with tmp.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected download checksum")
    tmp.replace(path)


if __name__ == "__main__":
    main()
