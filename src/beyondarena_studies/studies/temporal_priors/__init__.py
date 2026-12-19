"""Controlled synthetic temporal tasks: which temporal properties make tabular models struggle.

Each dataset is one realization of one prior family (constant, linear trend, seasonality, AR(1), Gaussian
process, level shift), turned into a multivariate regression task (a target series and known-future
covariates), sub-sampled from a regular grid and curated by Data Foundry as a BeyondArena temporal task.

* ``priors.py``: the prior families, the latent signal of one series on the regular grid.
* ``design.py``: one dataset's design (prior, size, realization, time axis, mixing) and its build: the
  seeds, the kept rows, the mixing, the noise, the timestamps, and the record of the truth.
* ``summaries.py``: the results as tables: error over the noise floor, paired ratios between models and
  between arms, with bootstrap intervals over datasets.
* ``figures.py``: the figures of ``beyondarena-studies figures``, drawn from those tables.
* ``studies/synthetic/generators/temporal_priors.py``: the Data Foundry definitions of the study's grid.

``docs/temporal_priors.md`` describes the study.
"""

from __future__ import annotations
