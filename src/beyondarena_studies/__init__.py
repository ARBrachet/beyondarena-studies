"""Studies of tabular models on BeyondArena's tasks, and on synthetic tasks curated the same way.

The pipeline (``data``, ``arms``, ``pipeline``, ``analysis``) runs a grid of datasets, arms, models,
splits and seeds under the benchmark's own preprocessing and protocols; each study (``studies/``)
adds its arms, datasets and checks. See README.md.
"""

from __future__ import annotations

__version__ = "0.2.0"
