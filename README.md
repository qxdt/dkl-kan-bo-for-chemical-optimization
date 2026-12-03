# DKL-KAN Bayesian optimization for chemical processes

This repository contains three Aspen Plus process-optimization case studies
that combine Bayesian optimization with Gaussian-process (GP), deep-kernel
MLP-GP, and deep-kernel KAN-GP surrogate models.

## Repository layout

| Path | Description |
| --- | --- |
| `ED/` | ED case Notebook, initial dataset, and Aspen Plus backup model |
| `HDA/` | HDA case Notebook, initial dataset, and Aspen Plus backup model |
| `ORC/` | ORC case Notebook, initial dataset, and Aspen Plus backup model |
| `Gpmodel.py` | Standard GP surrogate implementation |
| `NNGPmodel.py` | MLP feature extractor with a GP output layer |
| `KANGPmodel.py` | KAN feature extractor with a GP output layer |
| `kan1.py` | Local KAN layer implementation |
| `requirements.txt` | Python dependencies used by the shared modules and Notebooks |

Each case directory keeps its Notebook next to the matching workbook and
Aspen `.bkp` file. The Notebooks include a small path bootstrap so they can be
opened from either the repository root or the individual case directory.

## Requirements

- Windows with Aspen Plus installed
- Python 3 and JupyterLab (or another Jupyter-compatible editor)
- The Python packages listed in `requirements.txt`

Install the Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

The Notebooks currently use the Aspen COM identifier
`Apwn.Document.38.0`. Adjust that identifier if your installed Aspen Plus
version exposes a different COM version.

## Running a case

1. Open the repository in JupyterLab or VS Code.
2. Choose one case Notebook:
   - `ED/ED_DKL_BO.ipynb`
   - `HDA/HDA_DKL_BO.ipynb`
   - `ORC/ORC_DKL_BO.ipynb`
3. Confirm the case workbook and `.bkp` model are present in the same case
   directory.
4. Review the variable bounds, surrogate selection, run counts, and Aspen
   node paths before executing cells.
5. Run the Notebook cell by cell.

### Candidate refresh mode

Each case Notebook exposes the following configuration in its multi-run BO
cell:

```python
REFRESH_CANDIDATES_EACH_ITERATION = False
```

Keep it `False` to reuse one fixed candidate set for the complete BO run. Set
it to `True` to generate a new seeded Sobol candidate set before every BO
iteration. Candidate regeneration can be computationally expensive for the
large ED and HDA search spaces.

Generated CSV, Excel, image, history, cache, and result files are ignored by
Git. Source workbooks and Aspen backup models remain tracked.

## Important execution note

The final cleanup cell in each Notebook may terminate an `AspenPlus.exe`
process. Review that cell before running it if other Aspen Plus sessions are
open. Aspen simulations were not executed as part of repository packaging;
the packaging checks cover file references, Notebook structure, and Python
syntax only.

## Third-party notice

The KAN implementation includes code derived from the MIT-licensed
`efficient-kan` project. See `THIRD_PARTY_NOTICES.md` and
`LICENSES/efficient-kan-MIT.txt`.
