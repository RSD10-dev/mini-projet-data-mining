"""Combine les résultats lorsque les extensions ont tourné dans une tâche séparée."""
import pandas as pd
from scripts.train import RESULTS


def main():
    primary = RESULTS / "benchmark.csv"
    files = [primary, RESULTS / "extensions.csv"]
    merged = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    merged.drop_duplicates("model", keep="last").to_csv(primary, index=False)


if __name__ == "__main__":
    from scripts.release_guard import require_workspace

    require_workspace()
    main()
