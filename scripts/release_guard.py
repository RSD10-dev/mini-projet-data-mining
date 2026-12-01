"""Reserve experiment writes for an isolated reproduction workspace."""
from src.preprocessing import ROOT


def require_workspace():
    if not (ROOT / ".experiment-workspace").is_file():
        raise SystemExit("Utiliser python -m scripts.run_pipeline --output CHEMIN pour reproduire sans écraser la livraison.")
