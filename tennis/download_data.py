"""Step 0 of the tennis pipeline: download the raw data.

Fetches the men's Match Charting Project files (~130 MB) from Jeff Sackmann's
GitHub repository into data/raw/. Files already on disk are skipped.

Data: https://github.com/JeffSackmann/tennis_MatchChartingProject
License: CC BY-NC-SA 4.0 (credit Jeff Sackmann, non-commercial, share alike).
"""
import os
import shutil
import subprocess
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(ROOT, "data", "raw")
BASE_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master/"
FILES = [
    "charting-m-matches.csv",          # one row per match: players, date, tournament, surface
    "charting-m-points-to-2009.csv",   # one row per point, with the shot-by-shot codes
    "charting-m-points-2010s.csv",
    "charting-m-points-2020s.csv",
]


def fetch(url, path):
    """Download url to path. Prefers curl, because python.org builds of Python on
    macOS often reject HTTPS certificates until 'Install Certificates' is run."""
    if shutil.which("curl"):
        subprocess.run(["curl", "-fsSL", "-o", path, url], check=True)
    else:
        urllib.request.urlretrieve(url, path)


def main():
    """Download each file that isn't already in data/raw/."""
    os.makedirs(RAW_DIR, exist_ok=True)
    for name in FILES:
        path = os.path.join(RAW_DIR, name)
        if os.path.exists(path):
            print(f"already have {name}")
            continue
        print(f"downloading {name} ...", flush=True)
        fetch(BASE_URL + name, path + ".part")
        os.replace(path + ".part", path)    # only keep the file once it's complete
        print(f"  saved ({os.path.getsize(path) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
