"""Lighting: detect a badly exposed face crop; refuse it when too dark, optionally correct it."""

from faceguard.lighting.degrade import CONDITIONS, degrade
from faceguard.lighting.methods import METHODS, auto_gamma, clahe, gamma_then_clahe
from faceguard.lighting.stats import (
    LightingStats,
    Thresholds,
    can_enrol,
    classify,
    measure,
    too_dark,
)

__all__ = [
    "CONDITIONS",
    "METHODS",
    "LightingStats",
    "Thresholds",
    "auto_gamma",
    "can_enrol",
    "classify",
    "clahe",
    "degrade",
    "gamma_then_clahe",
    "measure",
    "too_dark",
]
