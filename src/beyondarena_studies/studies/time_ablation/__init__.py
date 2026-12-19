"""How much of each model's error on BeyondArena's temporal splits comes from the time columns.

The arms are defined in ``arms.py`` and applied by ``stage.py``; ``diagnostics.py`` checks the raw
splits. The configurations are in ``configs/time_ablation/``.
"""

from __future__ import annotations
