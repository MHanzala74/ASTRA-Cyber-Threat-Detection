# ICIT 2027 paper (double-blind submission build)

Every number, table and figure is generated from `results/` and `docs/` by `make_assets.py`
(output in `generated/` and `figures/`); `main.tex` contains no retyped numbers.

    make anon     # anonymous PDF for CMT3 (default; authors, system name, repo URL and AI disclosure hidden)
    make camera   # non-anonymous build (authors, system name, repo URL, AI disclosure in Acknowledgment)

Requires TeX Live with `IEEEtran` (IEEE conference class), `booktabs`, `microtype`, and Python 3 with matplotlib.
Limit: 6 pages including references (ICIT 2027 FAQ). Check the page count with `pdfinfo main.pdf`.
