"""Vérification du contenu et de l'empreinte de chaque fichier livré."""
import argparse
import hashlib
import json
import re
from urllib.parse import unquote

import pandas as pd
from src.preprocessing import DATA, ROOT
from scripts.verify_v3 import main as verify_protocol

MANIFEST = ROOT / "artifacts/sha256.json"
IGNORED = {".git", ".venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".experiment-workspace"}


def inventory():
    result = {}
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if set(rel.parts) & IGNORED or path == MANIFEST or not path.is_file():
            continue
        if rel.parts[:2] == ("data", "raw") and path.name != "README.md":
            continue
        data = path.read_bytes()
        assert data, rel
        result[rel.as_posix()] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()
    for name in ("provenance.json", "provenance_historique.json"):
        meta = json.loads((DATA.parent / name).read_text(encoding="utf-8"))
        panel = DATA if name == "provenance.json" else DATA.with_name("panel_historique.csv.gz")
        assert hashlib.sha256(panel.read_bytes()).hexdigest() == meta["sha256"], panel
    verify_protocol()
    predictions = ROOT / "results/test_predictions.csv.gz"
    audit = json.loads((ROOT / "results/evaluation_integrity.json").read_text())
    assert hashlib.sha256(predictions.read_bytes()).hexdigest() == audit["predictions_sha256"]
    frame = pd.read_csv(predictions)
    assert len(frame) == 260000 and set(frame.groupby("model").size()) == {20000}
    assert not frame.duplicated(["model", "ligne"]).any()
    assert (ROOT / "docs/Rapport_MiniProject.pdf").read_bytes().startswith(b"%PDF-")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for link in re.findall(r"\]\(([^)]+)\)", readme):
        if not link.startswith(("http:", "https:", "#")):
            assert (ROOT / unquote(link.split("#")[0])).exists(), link
    entries = inventory()
    if args.write_manifest:
        MANIFEST.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        expected = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for path, record in expected.items():
            assert entries.get(path) == record, path
    print(f"{len(entries)} fichiers contrôlés, maxi {max(x['bytes'] for x in entries.values()):,} octets.")


if __name__ == "__main__":
    main()
