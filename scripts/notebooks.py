"""Convertit les sources scientifiques en notebooks reproductibles."""
import argparse
import re
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import nbformat as nbf
from nbclient import NotebookClient
from src.preprocessing import ROOT

SETUP = """
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'src/preprocessing.py').exists())
sys.path.insert(0, str(root))
from src.preprocessing import FIELDS, GROUP, TARGET, NUM, LABELS, load_panel, sanitize
from scripts.train import group_split

def csv(name, **kwargs):
    return pd.read_csv(root / "results" / (name + ".csv"), **kwargs)
"""

def run_in_process(notebook):
    """Exécute les cellules sans transport Jupyter, en conservant leurs sorties réelles."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.display import Image, display
    from IPython.utils.capture import capture_output

    shell = InteractiveShell.instance()
    shell.reset(new_session=True)

    def show():
        for number in plt.get_fignums():
            with BytesIO() as data:
                plt.figure(number).savefig(data, format="png", dpi=105, bbox_inches="tight")
                display(Image(data=data.getvalue()))
        plt.close("all")

    for count, cell in enumerate((c for c in notebook.cells if c.cell_type == "code"), 1):
        with capture_output(display=True) as captured, patch.object(plt, "show", show):
            outcome = shell.run_cell(cell.source, store_history=False)
        outcome.raise_error()
        cell.execution_count = count
        cell.outputs = [
            nbf.v4.new_output("stream", name=name, text=value)
            for name, value in (("stdout", captured.stdout), ("stderr", captured.stderr)) if value
        ]
        cell.outputs.extend(nbf.v4.new_output("display_data", data=output.data,
                                             metadata=output.metadata) for output in captured.outputs)
    notebook.metadata.execution_method = "IPython in-process"


def build(execute, in_process=False, selected=None, destination=None):
    destination = destination or ROOT / "notebooks"
    destination.mkdir(parents=True, exist_ok=True)
    for source in sorted((ROOT / "notebooks/sources").glob("*.py")):
        if selected and source.stem[:2] not in selected:
            continue
        cells = []
        blocks = re.split(r"^# %% *(\[markdown\])? *$", source.read_text(encoding="utf-8"), flags=re.M)
        for mark, body in zip(blocks[1::2], blocks[2::2]):
            value = body.strip()
            if mark:
                markdown = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#")
                                      for line in value.splitlines())
                cells.append(nbf.v4.new_markdown_cell(markdown))
            else:
                cells.append(nbf.v4.new_code_cell(value))
        cells.insert(1, nbf.v4.new_code_cell(SETUP.strip()))
        notebook = nbf.v4.new_notebook(cells=cells,
            metadata={"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}})
        if in_process:
            run_in_process(notebook)
        elif execute:
            NotebookClient(notebook, timeout=180, resources={"metadata": {"path": str(ROOT)}}).execute()
        nbf.validate(notebook)
        target = destination / (source.stem + ".ipynb")
        staged = target.with_suffix(".tmp")
        nbf.write(notebook, staged)
        staged.replace(target)
        print(source.stem, len(cells), "cellules", "exécuté" if execute or in_process else "généré", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--in-process", action="store_true")
    mode.add_argument("--generate", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--only", nargs="+", metavar="NUMÉRO")
    args = parser.parse_args()
    if args.generate and (args.output is None or args.output.resolve() == ROOT / "notebooks"):
        parser.error("--generate exige un dossier --output distinct des carnets exécutés.")
    build(args.execute, args.in_process, args.only, args.output)
