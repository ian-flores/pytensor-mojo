"""The pinned notebook checkouts, the Phase 0 pilot set and the Phase 1 census list.

The gallery notebooks live in a shallow, sparse clone of pymc-examples at ``PINNED_SHA``,
under ``.cache/pymc-examples``. The core notebooks hosted on the PyMC docs site come from a
sparse clone of the pymc repository at the tag of the installed PyMC (``PYMC_SHA``), under
``.cache/pymc-docs``. Both are git-ignored; ``harness.py --fetch`` creates them.
"""
from __future__ import annotations

from dataclasses import dataclass

REPO = "https://github.com/pymc-devs/pymc-examples.git"
# pymc-examples main as of 2026-11-13 (the newest commit on 2026-11-29)
PINNED_SHA = "ab4b347e91b648c84d4dd763625e0bb54ac4cdd5"
# only notebooks, helper modules and the bundled data are checked out
SPARSE = ["/examples/**/*.ipynb", "/examples/**/*.py", "/examples/**/*.mplstyle", "/examples/data/",
          "/examples/statistical_rethinking_lectures/data/", "/examples/statistical_rethinking_lectures/images/"]


# PyMC docs site core notebooks ("Introductory" / "Library Fundamentals" on the gallery page)
PYMC_REPO = "https://github.com/pymc-devs/pymc.git"
PYMC_TAG = "v6.4.0"   # the PyMC version in pixi.lock
PYMC_SHA = "9af5038e05a2dfca9256b5bd24d44b63085d4f02"
PYMC_SPARSE = ["/docs/source/learn/core_notebooks/"]
CORE_DIR = "docs/source/learn/core_notebooks"


@dataclass(frozen=True)
class Notebook:
    path: str            # relative to the clone root
    section: str
    expected: str        # first-pass tier guess from the plan, replaced by the measured one
    note: str = ""
    repo: str = "pymc-examples"   # or "pymc-docs"

    @property
    def id(self) -> str:
        return self.path.rsplit("/", 1)[-1].removesuffix(".ipynb")


PILOT = [
    Notebook("examples/generalized_linear_models/GLM-poisson-regression.ipynb", "Generalized Linear Models", "A",
             "Bambi formula model; pm.sample is reached through bambi.Model.fit"),
    Notebook("examples/generalized_linear_models/GLM-robust.ipynb", "Generalized Linear Models", "A"),
    # swapped in for multilevel_modeling, which fails upstream before its first pm.sample
    # (cell 25: DataTree has no .squeeze on PyMC 6.4 / ArviZ 1.x); see SWAPPED
    Notebook("examples/generalized_linear_models/GLM-truncated-censored-regression.ipynb",
             "Generalized Linear Models", "B", "pm.Truncated / pm.Censored need normal CDFs"),
    Notebook("examples/case_studies/hierarchical_partial_pooling.ipynb", "Case Studies", "A"),
    Notebook("examples/case_studies/BEST.ipynb", "Case Studies", "A", "uses preliz for a prior plot"),
    Notebook("examples/survival_analysis/weibull_aft.ipynb", "Survival Analysis", "B",
             "censoring through pm.Potential with log survival functions; samples with numpyro"),
    Notebook("examples/gaussian_processes/GP-Marginal.ipynb", "Gaussian Processes", "B",
             "marginal GP; one chain with numpyro"),
    Notebook("examples/time_series/AR.ipynb", "Time Series", "B", "pm.AR (Scan)"),
    Notebook("examples/bart/bart_introduction.ipynb", "BART", "C", "PGBART step"),
    Notebook("examples/statistical_rethinking_lectures/12-Multilevel_Models.ipynb", "Statistical Rethinking Lectures",
             "A", "reedfrogs and friends; imports the lecture utils module"),
]

# suggested pilot notebooks replaced because they fail upstream with the baselines alone
SWAPPED = {
    "multilevel_modeling": "fails at cell 25 before any pm.sample: prior_checks.prior.squeeze() on a "
                           "DataTree (PyMC 6.4 returns DataTree; the notebook expects InferenceData)",
}

BY_ID = {nb.id: nb for nb in PILOT}


def census(examples_root, pymc_docs_root) -> list[Notebook]:
    """Every gallery notebook: all of pymc-examples/examples plus the PyMC core notebooks.

    Sorted by section, then name, so a census run is reproducible and resumable.
    """
    import pathlib
    out = []
    ex = pathlib.Path(examples_root)
    for p in sorted((ex / "examples").rglob("*.ipynb")):
        rel = p.relative_to(ex).as_posix()
        if "/.ipynb_checkpoints/" in rel:
            continue
        out.append(Notebook(rel, rel.split("/")[1], "?"))
    core = pathlib.Path(pymc_docs_root) / CORE_DIR
    for p in sorted(core.glob("*.ipynb")) if core.is_dir() else []:
        out.append(Notebook(p.relative_to(pymc_docs_root).as_posix(), "core_notebooks", "?", repo="pymc-docs"))
    return out
