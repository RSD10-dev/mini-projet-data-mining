"""Télécharge le train officiel dans un dossier temporaire et prépare le panel."""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile
from shutil import copyfileobj

from src.preprocessing import ROOT

URL = "https://www.kaggle.com/api/v1/datasets/download/parisrohan/credit-score-classification"


def main():
    with TemporaryDirectory() as directory:
        archive, raw = [Path(directory) / name for name in ("download.zip", "train.csv")]
        with urlopen(URL, timeout=60) as response, archive.open("wb") as output:
            copyfileobj(response, output)
        with ZipFile(archive) as dataset, dataset.open("train.csv") as source, raw.open("wb") as output:
            copyfileobj(source, output)
        subprocess.run([sys.executable, "-m", "scripts.prepare", str(raw), "--kaggle"], cwd=ROOT, check=True)


if __name__ == "__main__":
    from scripts.release_guard import require_workspace

    require_workspace()
    main()
