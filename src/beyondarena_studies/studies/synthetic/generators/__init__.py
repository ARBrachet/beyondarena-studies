"""Synthetic dataset generators: one module per family of datasets.

Every module of this package is imported when a configuration uses ``source = "synthetic"``, so a
class decorated with ``@register_synthetic`` here is available by its ``unique_name``. See
``beyondarena_studies.data.synthetic`` for the base class and ``docs/synthetic.md`` for a template.
"""

from __future__ import annotations
