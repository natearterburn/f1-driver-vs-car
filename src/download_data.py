"""Download the pinned F1DB release into data/raw. Run once: python src/download_data.py"""
import io
import urllib.request
import zipfile
from pathlib import Path

VERSION = "v2026.23.0"  # complete 2026 season; pinned so results reproduce
URL = f"https://github.com/f1db/f1db/releases/download/{VERSION}/f1db-csv.zip"
KEEP = {"f1db-races-qualifying-results.csv", "f1db-races-race-results.csv"}

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL) as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
        for name in KEEP:
            (out / name).write_bytes(z.read(name))
            print("saved", out / name)
