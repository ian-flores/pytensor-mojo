"""The pinned pymc-examples checkout and the Phase 0 pilot set.

The gallery notebooks live in a shallow, sparse clone of pymc-examples at ``PINNED_SHA``,
under ``.cache/pymc-examples`` (git-ignored). ``harness.py --fetch`` creates it.
"""
from __future__ import annotations

from dataclasses import dataclass

REPO = "https://github.com/pymc-devs/pymc-examples.git"
# pymc-examples main as of 2026-11-13 (the newest commit on 2026-11-29)
PINNED_SHA = "ab4b347e91b648c84d4dd763625e0bb54ac4cdd5"
# only notebooks, helper modules and the bundled data are checked out
SPARSE = ["/examples/**/*.ipynb", "/examples/**/*.py", "/examples/**/*.mplstyle", "/examples/data/",
          "/examples/statistical_rethinking_lectures/data/"]


@dataclass(frozen=True)
class Notebook:
    path: str            # relative to the clone root
    section: str
    expected: str        # first-pass tier guess from the plan, replaced by the measured one
    note: str = ""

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
