"""Execute each learning notebook in a fresh kernel without overwriting learner work."""
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient

base = Path(__file__).resolve().parent
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
for path in sorted(base.glob("[0-9]*.ipynb")):
    print(path.name, flush=True)
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    NotebookClient(nb, timeout=300, kernel_name="python3").execute(cwd=str(base))
    assert any("text/html" in output.get("data", {}) for cell in nb.cells
               for output in cell.get("outputs", []))
    print("OK", flush=True)
