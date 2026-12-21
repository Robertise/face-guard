"""Lighting: detect a badly exposed face crop and fix it before recognition."""

from faceguard.lighting.degrade import CONDITIONS, degrade
from faceguard.lighting.methods import METHODS, auto_gamma, clahe, gamma_then_clahe
from faceguard.lighting.stats import LightingStats, Thresholds, classify, measure

__all__ = [
    "CONDITIONS",
    "METHODS",
    "LightingStats",
    "Thresholds",
    "auto_gamma",
    "classify",
    "clahe",
    "degrade",
    "gamma_then_clahe",
    "measure",
]
