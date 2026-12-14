from pathlib import Path
import nbformat
from nbclient import NotebookClient

EDA_DIR = Path(__file__).resolve().parent.parent
NB_PATH = EDA_DIR / "vfn_eda.ipynb"

print(f"Executing notebook {NB_PATH}...")
with open(NB_PATH, "r", encoding="utf-8") as f:
    nb = nbformat.read(f, as_version=4)

client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(EDA_DIR)}})
client.execute()

with open(NB_PATH, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print("Successfully executed all cells in EDA/vfn_eda.ipynb!")
