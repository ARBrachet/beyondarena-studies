"""Every arm a configuration can name.

To add a family of arms, define them in your study (as ``studies/time_ablation/arms.py`` does) and
add them to ``ARMS`` below. Names must be unique across studies.
"""

from __future__ import annotations

from beyondarena_studies.arms.base import Arm, BaseArm
from beyondarena_studies.studies.time_ablation.arms import RANDOM_ARMS, TIME_ARMS

ARMS: dict[str, Arm] = {"base": BaseArm(), **TIME_ARMS, **RANDOM_ARMS}


def get_arm(name: str) -> Arm:
    if name not in ARMS:
        raise ValueError(f"unknown arm {name!r}; known: {sorted(ARMS)}")
    return ARMS[name]
