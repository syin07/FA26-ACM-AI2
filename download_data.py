"""Step 0 of the tennis pipeline: download the raw data.

Fetches the men's and women's Match Charting Project files (~200 MB) from Jeff
Sackmann's GitHub repository into data/raw/. Files already on disk are skipped;
use --refresh to replace them with the latest version (new matches are added weekly).

Data: https://github.com/JeffSackmann/tennis_MatchChartingProject
License: CC BY-NC-SA 4.0 (credit Jeff Sackmann, non-commercial, share alike).
"""
import argparse
import os
import shutil
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(ROOT, "data", "raw")
BASE_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master/"
FILES = [
    "charting-m-matches.csv",          # one row per match: players, date, tournament, surface
    "charting-m-points-to-2009.csv",   # one row per point, with the shot-by-shot codes
    "charting-m-points-2010s.csv",
    "charting-m-points-2020s.csv",
    "charting-w-matches.csv",          # the same for the women's tour (used by player_transformer.py)
    "charting-w-points-to-2009.csv",
    "charting-w-points-2010s.csv",
    "charting-w-points-2020s.csv",
]


def fetch(url, path):
    """Download url to path. Prefers curl, because python.org builds of Python on
    macOS often reject HTTPS certificates until 'Install Certificates' is run."""
    if shutil.which("curl"):
        # Compressed (about 7x smaller); a transfer that stalls or drops is tried again.
        subprocess.run(["curl", "-fsSL", "--compressed", "--retry", "4", "--retry-all-errors",
                        "--speed-limit", "2000", "--speed-time", "20", "-o", path, url], check=True)
    else:
        urllib.request.urlretrieve(url, path)


def main():
    """Download each file that isn't already in data/raw/ (or all of them with --refresh)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refresh", action="store_true", help="download the latest version of every file")
    refresh = p.parse_args().refresh
    os.makedirs(RAW_DIR, exist_ok=True)

    def get(name):
        path = os.path.join(RAW_DIR, name)
        if os.path.exists(path) and not refresh:
            return f"already have {name}"
        fetch(BASE_URL + name, path + ".part")
        os.replace(path + ".part", path)    # only keep the file once it's complete
        return f"saved {name} ({os.path.getsize(path) / 1e6:.0f} MB)"

    print("Checking and downloading files ...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for message in pool.map(get, FILES):
            print(f"  {message}", flush=True)


if __name__ == "__main__":
    main()
