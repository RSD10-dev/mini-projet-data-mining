"""Run the full experiment in a new directory and publish it after validation."""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from src.preprocessing import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    raw = parser.add_mutually_exclusive_group()
    raw.add_argument("--raw", type=Path)
    raw.add_argument("--from-kaggle", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(ROOT):
        parser.error("Choisir un nouveau chemin en dehors du projet.")
    if args.jobs < 1:
        parser.error("--jobs doit être positif.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "experiment"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(
            ".git", ".venv", "__pycache__", ".pytest_cache", "*.zip", "*.tmp", "train.csv", "train_clean.csv"))
        (work / ".experiment-workspace").touch()

        def run(module, *options):
            subprocess.run([sys.executable, "-m", module, *options], cwd=work, check=True)

        if args.from_kaggle:
            run("scripts.fetch_kaggle")
        elif args.raw:
            run("scripts.prepare", str(args.raw.resolve()), "--kaggle")
        run("scripts.train_v3", "--jobs", str(args.jobs))
        run("scripts.train_v3", "--merge")
        run("scripts.svm_exact")
        run("scripts.analyze", "--shap")
        run("scripts.reconcile")
        run("scripts.notebooks", "--in-process")
        run("scripts.report")
        shutil.rmtree(work / "assets/screenshots", ignore_errors=True)
        run("scripts.readme_v3")
        run("scripts.verify", "--extended")
        run("scripts.verify_v3")
        subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=work, check=True)
        run("scripts.verify_final", "--write-manifest")
        if output.exists():
            raise FileExistsError(output)
        work.rename(output)
    print(output)


if __name__ == "__main__":
    main()
