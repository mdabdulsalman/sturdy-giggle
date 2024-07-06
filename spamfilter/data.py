"""Download and load the UCI SMS Spam Collection (CC BY 4.0, Almeida & Hidalgo 2011)."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_FILE = DATA_DIR / "SMSSpamCollection"


def download(force: bool = False) -> Path:
    """Fetch the dataset into data/ unless it is already there."""
    if RAW_FILE.exists() and not force:
        return RAW_FILE
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    RAW_FILE.write_bytes(archive.read("SMSSpamCollection"))
    return RAW_FILE


def load() -> pd.DataFrame:
    """Return a DataFrame with columns `text` and `spam` (1 = spam, 0 = ham)."""
    path = download()
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        label, _, text = line.partition("\t")
        if label in ("ham", "spam"):
            rows.append((text, int(label == "spam")))
    df = pd.DataFrame(rows, columns=["text", "spam"])
    return df.drop_duplicates("text").reset_index(drop=True)


if __name__ == "__main__":
    df = load()
    print(f"{len(df)} unique messages, {df.spam.mean():.1%} spam")
